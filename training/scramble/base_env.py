"""Batched MuJoCo-Warp training env for Box Scramble, stage 1: sprint across the empty room.

GPU trains, CPU referees. This env reproduces env/sim.py's control law (PD through the actuator ->
joint address map, which is NOT a flat slice on the 22-DoF model), its 136-float observation and
its termination gates, across N worlds with per-world wind and floor friction.

Stage 1 has no box field: 199 free bodies per world would cost orders of magnitude in
throughput, and a policy first has to be able to run. The room geometry (start plinth, floor
slabs, 1.6 m finish platform) is the referee's own. The episode is a sprint: it succeeds when the
pelvis passes `goal_x` (default: the end of the mixed field, 45 m), before the platform wall.
"""

from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from . import contract as C
from .rays import RoomRays


@wp.kernel
def _pd_kernel(qpos: wp.array2d(dtype=wp.float32), qvel: wp.array2d(dtype=wp.float32),
               target: wp.array2d(dtype=wp.float32), kp: wp.array(dtype=wp.float32),
               kd: wp.array(dtype=wp.float32), qadr: wp.array(dtype=wp.int32),
               vadr: wp.array(dtype=wp.int32), ctrl: wp.array2d(dtype=wp.float32)):
    w, j = wp.tid()
    ctrl[w, j] = (target[w, j] - qpos[w, qadr[j]]) * kp[j] - qvel[w, vadr[j]] * kd[j]


class ScrambleSprintEnv:
    """rsl_rl VecEnv: nworld-batched empty-room sprint under the Box Scramble contract."""

    def __init__(self, num_envs: int = 4096, device: str = "cuda", seed: int = 0,
                 mempool_reserve_gib: float = 4.0, njmax: int = 384, nacon_per_world: int = 96,
                 max_steps: int = 2000, goal_x: float = 45.0,
                 friction_range: tuple[float, float] = (0.5, 1.1), wind_max: float = 9.0,
                 speed_scale: float = 3.0, speed_clip: float = 3.0, speed_exp: float = 1.0,
                 accel_w: float = 0.0, act_rate_w: float = 0.01, act_w: float = 0.005,
                 arm_act_w: float = 0.02, upright_w: float = 0.0,
                 heading_w: float = 0.0, yaw_rate_w: float = 0.0, tilt_w: float = 0.0,
                 fall_penalty: float = 40.0, complete_bonus: float = 150.0,
                 fast_init_frac: float = 0.0, fast_init_range: tuple[float, float] = (2.0, 6.0),
                 start_x_range: tuple[float, float] = (0.0, 0.0), scene_xml: str | None = None):
        self.num_envs = N = num_envs
        self.num_actions = C.ACT_DIM
        self.device = device
        self.max_episode_length = int(max_steps)
        self.goal_x = float(goal_x)
        self.cfg = {"num_envs": N, "goal_x": goal_x, "max_steps": max_steps}
        torch.manual_seed(seed)

        mjm = mujoco.MjModel.from_xml_string(scene_xml or C.empty_room_xml(), C.mesh_assets())
        mjm.opt.timestep = C.PHYS_DT
        mjm.opt.density = C.AIR_DENSITY
        course_gids = []
        for gid in range(mjm.ngeom):   # sim._make_surface_friction_authoritative
            name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith(C.GEOM_PREFIX):
                mjm.geom_priority[gid] = 1
                course_gids.append(gid)
            elif name.startswith("box_"):
                mjm.geom_priority[gid] = 1
        self.mjm = mjm
        trn = mjm.actuator_trnid[:, 0]
        qadr = mjm.jnt_qposadr[trn].astype(np.int32)
        vadr = mjm.jnt_dofadr[trn].astype(np.int32)
        self.pelvis = mjm.body("pelvis").id
        self.wrists = [mjm.body("left_wrist_roll_link").id, mjm.body("right_wrist_roll_link").id]

        wp.init()
        dev = wp.get_device()
        if wp.is_mempool_supported(dev):
            wp.set_mempool_release_threshold(dev, int(mempool_reserve_gib * (1 << 30)))
        self.wp_stream = wp.Stream(dev)
        wp.set_stream(self.wp_stream, device=dev)
        torch.cuda.set_stream(torch.cuda.ExternalStream(self.wp_stream.cuda_stream))

        self.m = mjw.put_model(mjm, batch_sizes={"geom_friction": N})
        self.m.opt.wind = wp.zeros(N, dtype=wp.vec3)
        self.d = mjw.make_data(mjm, nworld=N, njmax=njmax, naconmax=N * nacon_per_world)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.xpos = wp.to_torch(self.d.xpos)
        # referee reads the pelvis frame from xmat (kinematics of the last substep, before its
        # integration), not from qpos -- use the same array or grav/lin/ang drift by ~2e-3
        self.xmat = wp.to_torch(self.d.xmat)
        self.friction = wp.to_torch(self.m.geom_friction)
        self.wind = wp.to_torch(self.m.opt.wind)
        self.course_gids = torch.tensor(course_gids, device=device)

        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.kp, self.kd = f32(C.KP), f32(C.KD)
        self.default_angles = f32(C.DEFAULT_ANGLES)
        self.qadr = torch.tensor(qadr, dtype=torch.long, device=device)
        self.vadr = torch.tensor(vadr, dtype=torch.long, device=device)
        self.scan_off = f32([[dx, dy] for dx in C.SCAN_X for dy in C.SCAN_Y])
        self.over_dx = f32(C.OVERHEAD_X)
        self.rays = self.make_rays()

        self.friction_range = friction_range
        self.wind_max = float(wind_max)
        self.speed_scale, self.speed_clip, self.speed_exp = speed_scale, speed_clip, speed_exp
        self.accel_w, self.act_rate_w, self.act_w = accel_w, act_rate_w, act_w
        self.arm_act_w, self.upright_w = arm_act_w, upright_w
        # "Look ahead": v1 ran with its heading swinging +-40 deg per stride and the torso leaning
        # 10-20 deg, because only 0.05*cos(yaw) cared. Penalise squared yaw off +x, yaw rate, and
        # the horizontal part of the body-frame gravity vector (pitch + roll).
        self.heading_w, self.yaw_rate_w, self.tilt_w = heading_w, yaw_rate_w, tilt_w
        self.fall_penalty, self.complete_bonus = fall_penalty, complete_bonus
        self.fast_init_frac, self.fast_init_range = fast_init_frac, fast_init_range
        self.start_x_range = start_x_range

        self.steps = torch.zeros(N, dtype=torch.long, device=device)
        self.episode_length_buf = self.steps
        self.action = torch.zeros(N, C.ACT_DIM, device=device)
        self.prev_action = torch.zeros_like(self.action)
        self.max_x = torch.zeros(N, device=device)
        self.prev_vel = torch.zeros(N, device=device)
        self.mu = torch.zeros(N, device=device)

        self.target = torch.zeros(N, C.ACT_DIM, device=device)
        self._target_wp = wp.from_torch(self.target)
        self._kp_wp, self._kd_wp = wp.from_torch(self.kp), wp.from_torch(self.kd)
        self._qadr_wp = wp.array(qadr, dtype=wp.int32, device=dev)
        self._vadr_wp = wp.array(vadr, dtype=wp.int32, device=dev)

        self._reset_idx(torch.arange(N, device=device))
        mjw.forward(self.m, self.d)

        def _loop():
            for _ in range(C.FRAME_SKIP):
                wp.launch(_pd_kernel, dim=(N, C.ACT_DIM),
                          inputs=[self.d.qpos, self.d.qvel, self._target_wp, self._kp_wp,
                                  self._kd_wp, self._qadr_wp, self._vadr_wp, self.d.ctrl])
                mjw.step(self.m, self.d)
                self.after_physics_step()

        self._loop = _loop
        self.graph = None
        try:
            _loop()
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                _loop()
            self.graph = cap.graph
        except Exception as e:  # pragma: no cover
            print(f"[scramble env] CUDA graph capture unavailable, eager loop: {e}")
        self._reset_idx(torch.arange(N, device=device))
        mjw.forward(self.m, self.d)

    def make_rays(self):
        return RoomRays(self.device)

    def after_physics_step(self):
        """Optional training instrumentation, captured with the physics graph."""
        pass

    # ------------------------------------------------------------------
    def _reset_idx(self, idx: torch.Tensor) -> None:
        n = idx.numel()
        if n == 0:
            return
        dev = self.device
        u = lambda *s: (torch.rand(*s, device=dev) * 2 - 1) * C.RESET_NOISE
        nq, nv = self.qpos.shape[1], self.qvel.shape[1]
        q = torch.as_tensor(self.mjm.qpos0, dtype=torch.float32, device=dev).repeat(n, 1)
        q[:, 0] = C.START_X
        lo, hi = self.start_x_range
        if hi > lo:   # optional spawn further down the room (uniform, per world)
            q[:, 0] = torch.where(torch.rand(n, device=dev) < 0.5, q[:, 0],
                                  lo + (hi - lo) * torch.rand(n, device=dev))
        q[:, 2] = C.PLINTH_TOP + 0.793
        q[:, 3] = 1.0
        q[:, self.qadr] = self.default_angles
        q[:, :7 + C.ACT_DIM] += u(n, 7 + C.ACT_DIM)
        v = torch.zeros(n, nv, device=dev)
        v[:, :6 + C.ACT_DIM] = u(n, 6 + C.ACT_DIM)
        if self.fast_init_frac > 0:
            pick = torch.rand(n, device=dev) < self.fast_init_frac
            a, b = self.fast_init_range
            v[:, 0] = torch.where(pick, a + (b - a) * torch.rand(n, device=dev), v[:, 0])
        self.qpos[idx] = q
        self.qvel[idx] = v
        self.steps[idx] = 0
        self.action[idx] = 0.0
        self.prev_action[idx] = 0.0
        self.max_x[idx] = q[:, 0]
        self.prev_vel[idx] = 0.0

        flo, fhi = self.friction_range
        mu = flo + (fhi - flo) * torch.rand(n, device=dev)
        self.mu[idx] = mu
        self.friction[idx.unsqueeze(1), self.course_gids.unsqueeze(0), 0] = mu[:, None]
        speed = self.wind_max * torch.rand(n, device=dev)
        direc = 2 * math.pi * torch.rand(n, device=dev)
        self.wind[idx, 0] = -speed * torch.cos(direc)
        self.wind[idx, 1] = -speed * torch.sin(direc)
        self.wind[idx, 2] = 0.0

    # ------------------------------------------------------------------
    def _rot_rows(self):
        q = self.qpos
        qw, qx, qy, qz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return self.xmat[:, self.pelvis], yaw   # (N,3,3) body->world, yaw from qpos as sim.py

    def _obs(self) -> torch.Tensor:
        q, v = self.qpos, self.qvel
        px, py, pz = q[:, 0], q[:, 1], q[:, 2]
        R, yaw = self._rot_rows()
        RT = R.transpose(1, 2)
        lin = (RT @ v[:, 0:3, None]).squeeze(-1)
        ang = (RT @ v[:, 3:6, None]).squeeze(-1)
        grav = -R[:, 2, :]
        c, s = torch.cos(yaw), torch.sin(yaw)

        off = self.scan_off
        wx = px[:, None] + c[:, None] * off[:, 0] - s[:, None] * off[:, 1]
        wy = py[:, None] + s[:, None] * off[:, 0] + c[:, None] * off[:, 1]
        scan = (self.rays.ground_z(wx, wy) - pz[:, None]).clamp(-C.SCAN_CLIP, C.SCAN_CLIP)
        ox = px[:, None] + c[:, None] * self.over_dx
        oy = py[:, None] + s[:, None] * self.over_dx
        over = self.rays.up_dist(ox, oy, (pz + 0.05)[:, None].expand_as(ox))
        ground = self.rays.ground_z(px, py)
        phase = (self.steps.float() * C.CTRL_DT % C.GAIT_PERIOD) / C.GAIT_PERIOD

        wrist = self.xpos[:, self.wrists, :]                         # (N, 2, 3)
        dirxy = torch.stack([c, s], -1)[:, None, :].expand(-1, 2, -1)
        hand = self.rays.forward_dist(wrist, dirxy, C.HAND_RAY_RANGE)

        return torch.cat([
            grav, ang * 0.25, lin * 2.0,
            q[:, self.qadr] - self.default_angles, v[:, self.vadr] * 0.05, self.action,
            torch.sin(2 * math.pi * phase)[:, None], torch.cos(2 * math.pi * phase)[:, None],
            torch.sin(yaw)[:, None], torch.cos(yaw)[:, None],
            py[:, None], ((C.ROOM_LENGTH - px) / 10.0)[:, None],
            (pz - ground).clamp(-C.SCAN_CLIP, C.SCAN_CLIP)[:, None],
            scan, over, hand,
        ], -1)

    def _privileged(self) -> torch.Tensor:
        return torch.cat([self.mu[:, None], self.wind[:, :2] / 10.0,
                          self.qvel[:, 0:3], self.qpos[:, 2:3]], -1)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self._obs(), "privileged": self._privileged()},
                          batch_size=[self.num_envs], device=self.device)

    def _run_substeps(self) -> None:
        if self.graph is None:
            self._loop()
            return
        try:
            wp.capture_launch(self.graph)
        except RuntimeError:
            torch.cuda.empty_cache()
            try:
                wp.capture_launch(self.graph)
            except RuntimeError as e:
                print(f"[scramble env] graph replay failed twice, eager from now: {e}", flush=True)
                self.graph = None
                self._loop()

    # ------------------------------------------------------------------
    def step(self, actions: torch.Tensor):
        self.prev_action.copy_(self.action)
        self.action.copy_(actions.clamp(-10.0, 10.0))
        self.target.copy_(self.action * C.ACTION_SCALE + self.default_angles)
        self._run_substeps()
        self.steps += 1

        q, v = self.qpos, self.qvel
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        prev_max = self.max_x.clone()
        self.max_x.copy_(torch.maximum(self.max_x, x))

        glitch = (~torch.isfinite(q).all(-1)) | (~torch.isfinite(v).all(-1)) \
            | (v.abs().amax(-1) > C.QVEL_GLITCH_LIMIT)
        upright = self.xmat[:, self.pelvis, 2, 2]
        ground = self.rays.ground_z(x, y)
        fell = (upright < C.UPRIGHT_MIN) | ((z - ground) < C.FALL_CLEARANCE) | glitch
        oob = y.abs() > C.TRACK_HALF_W
        goal = (x >= self.goal_x) & ~fell & ~oob
        timeout = (self.steps >= self.max_episode_length) & ~goal & ~fell & ~oob
        dones = goal | fell | oob | timeout

        # ---- reward: progress speed first -------------------------------
        vel = (self.max_x - prev_max) / C.CTRL_DT          # only new ground counts (score = max_x)
        vx = v[:, 0]
        accel = (vx - self.prev_vel) / C.CTRL_DT
        self.prev_vel.copy_(vx)
        vn = (vel / self.speed_scale).clamp(max=self.speed_clip)
        back = (vx / self.speed_scale).clamp(max=0.0)        # walking backwards costs
        R, yaw = self._rot_rows()
        tilt = R[:, 2, 0] ** 2 + R[:, 2, 1] ** 2      # |grav_xy|^2 in the pelvis frame
        yaw_rate = v[:, 5]
        legs, arms = self.action[:, :C.N_LEG_DOF], self.action[:, C.N_LEG_DOF:]
        reward = vn.pow(self.speed_exp) + 0.5 * back \
            + self.accel_w * (accel / 20.0).clamp(0.0, 1.0) \
            + 0.02 + 0.05 * torch.cos(yaw) \
            - self.heading_w * yaw ** 2 \
            - self.yaw_rate_w * yaw_rate ** 2 \
            - self.tilt_w * tilt \
            - 0.1 * (y / C.TRACK_HALF_W) ** 2 \
            + self.upright_w * upright \
            - self.act_rate_w * (self.action - self.prev_action).pow(2).mean(-1) \
            - self.act_w * legs.pow(2).mean(-1) - self.arm_act_w * arms.pow(2).mean(-1)
        reward = torch.where(fell | oob, reward - self.fall_penalty, reward)
        time_left = 1.0 - self.steps.float() / self.max_episode_length
        reward = torch.where(goal, reward + self.complete_bonus * (1.0 + time_left), reward)

        progress = ((self.max_x - C.START_X) / (C.ROOM_LENGTH - C.START_X)).clamp(0, 1)
        log = {"vel": vx.mean(), "vel_max": vx.max(), "max_x": self.max_x.mean(),
               "abs_yaw_deg": yaw.abs().mean() * 57.3, "tilt_deg": tilt.sqrt().mean() * 57.3,
               "fell_frac": fell.float().mean(), "oob_frac": oob.float().mean(),
               "goal_frac": goal.float().mean()}
        ended = dones.float()
        if ended.sum() > 0:
            log["ep_progress"] = (progress * ended).sum() / ended.sum()
        extras = {"time_outs": timeout, "log": log, "term_progress": progress.clone(),
                  "term_fell": fell.clone(), "term_goal": goal.clone()}
        self._reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))
        return self.get_observations(), reward, dones, extras

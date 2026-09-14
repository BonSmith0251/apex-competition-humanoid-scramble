"""Finite-horizon walking/balance tasks on the referee's empty room geometry.

Actor observations remain exactly 136 wide. Speed is a fixed curriculum objective,
not an unavailable command channel. Final policy walks at the last stage's speed.
"""
import math

import mujoco_warp as mjw
import torch
import warp as wp

from training.curriculum import STAGES
from . import contract as C
from .base_env import ScrambleSprintEnv


class WalkingEnv(ScrambleSprintEnv):
    def __init__(self, num_envs=4096, seed=13, stage=0, device="cuda"):
        self.stage_index = stage
        self.stage = STAGES[stage]
        super().__init__(num_envs=num_envs, device=device, seed=seed,
                         max_steps=round(self.stage.seconds / C.CTRL_DT),
                         friction_range=self.stage.friction, wind_max=self.stage.wind,
                         mempool_reserve_gib=2.0)
        self.start_position = torch.zeros(num_envs, 2, device=device)
        self.speed_error_sum = torch.zeros(num_envs, device=device)
        self.yaw_sum = torch.zeros(num_envs, device=device)
        self.tilt_sum = torch.zeros(num_envs, device=device)
        self.max_lateral = torch.zeros(num_envs, device=device)
        self.max_drift = torch.zeros(num_envs, device=device)
        self.push_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.reset_all()

    def set_stage(self, index):
        self.stage_index, self.stage = index, STAGES[index]
        self.max_episode_length = round(self.stage.seconds / C.CTRL_DT)
        self.friction_range, self.wind_max = self.stage.friction, self.stage.wind
        self.reset_all()

    def _reset_idx(self, idx):
        super()._reset_idx(idx)
        n = idx.numel()
        if not n:
            return
        # Use valid unit quaternions after adding the referee's pose noise.
        yaw = (2 * torch.rand(n, device=self.device) - 1) * self.stage.yaw_reset
        self.qpos[idx, 3] = torch.cos(yaw / 2)
        self.qpos[idx, 4:6] = 0
        self.qpos[idx, 6] = torch.sin(yaw / 2)
        self.qpos[idx, 1] = (2 * torch.rand(n, device=self.device) - 1) * self.stage.lateral_reset
        # Remove history-dependent physics state from recycled episodes.
        for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied"):
            array = getattr(self.d, name, None)
            if array is not None:
                wp.to_torch(array)[idx] = 0
        self.target[idx] = self.default_angles
        if hasattr(self, "start_position"):
            self.start_position[idx] = self.qpos[idx, :2]
            for name in ("speed_error_sum", "yaw_sum", "tilt_sum", "max_lateral", "max_drift", "push_count"):
                getattr(self, name)[idx] = 0

    def reset_all(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.forward(self.m, self.d)
        return self.get_observations()

    def _privileged(self):
        extra = torch.stack([
            1 - self.steps.float() / self.max_episode_length,
            torch.full_like(self.steps, self.stage.speed, dtype=torch.float32),
        ], -1)
        return torch.cat([super()._privileged(), extra], -1)

    def step(self, actions):
        # Velocity impulses are training disturbances, not a change to the action/PD contract.
        if self.stage.push_dv:
            pushed = (self.steps > 0) & (self.steps % 150 == 0)
            delta = (2 * torch.rand(self.num_envs, 2, device=self.device) - 1) * self.stage.push_dv
            self.qvel[:, :2] += delta * pushed[:, None]
            self.push_count += pushed.long()
        invalid = ~torch.isfinite(actions).all(-1)
        self.prev_action.copy_(self.action)
        self.action.copy_(torch.nan_to_num(actions).clamp(-10, 10))
        self.target.copy_(self.action * C.ACTION_SCALE + self.default_angles)
        self._run_substeps()
        self.steps += 1

        q, v = self.qpos, self.qvel
        finite = torch.isfinite(q).all(-1) & torch.isfinite(v).all(-1)
        glitch = ~finite | (v.abs().amax(-1) > C.QVEL_GLITCH_LIMIT) | invalid
        R, yaw = self._rot_rows()
        upright = R[:, 2, 2]
        tilt = torch.acos(upright.clamp(-1, 1))
        ground = self.rays.ground_z(q[:, 0], q[:, 1])
        fell = (upright < C.UPRIGHT_MIN) | (q[:, 2] - ground < C.FALL_CLEARANCE)
        oob = q[:, 1].abs() > C.TRACK_HALF_W
        failure = fell | oob | glitch
        horizon = self.steps >= self.max_episode_length
        dones = failure | horizon

        # Smooth start to walking; only the critic sees time remaining.
        target_speed = self.stage.speed * (self.steps.float() / 50).clamp(max=1)
        speed_error = (v[:, 0] - target_speed).square() + v[:, 1].square()
        self.speed_error_sum += torch.nan_to_num(speed_error, nan=1e4).clamp(max=1e4)
        self.yaw_sum += torch.nan_to_num(yaw.abs(), nan=math.pi)
        self.tilt_sum += torch.nan_to_num(tilt, nan=math.pi)
        # PPO creates temporaries under inference_mode; keep the original mutable
        # buffers so curriculum resets outside inference_mode remain valid.
        self.max_lateral.copy_(torch.maximum(self.max_lateral, torch.nan_to_num(q[:, 1].abs(), nan=100)))
        drift = (q[:, :2] - self.start_position).norm(dim=-1)
        self.max_drift.copy_(torch.maximum(self.max_drift, torch.nan_to_num(drift, nan=100)))
        self.max_x.copy_(torch.maximum(self.max_x, torch.nan_to_num(q[:, 0], nan=C.START_X)))
        speed_rmse = (self.speed_error_sum / self.steps).sqrt()
        mean_yaw = self.yaw_sum / self.steps
        mean_tilt = self.tilt_sum / self.steps
        distance = q[:, 0] - self.start_position[:, 0]

        success = (horizon & ~failure & (speed_rmse < self.stage.max_speed_rmse)
                   & (self.max_lateral < self.stage.max_lateral)
                   & (mean_yaw < 0.25) & (mean_tilt < 0.25))
        if self.stage.speed == 0:
            success &= self.max_drift < 0.35
        else:
            success &= distance >= self.stage.min_distance

        # Bounded velocity tracking rewards controlled walking, not uncontrolled sprinting.
        reward = (1.5 * torch.exp(-speed_error / 0.25)
                  + 0.3 * torch.exp(-yaw.square() / 0.1)
                  + 0.3 * torch.exp(-tilt.square() / 0.1)
                  - 0.2 * q[:, 1].square() - 0.02 * v[:, 5].square()
                  - 0.02 * (self.action - self.prev_action).square().mean(-1)
                  - 0.005 * self.action[:, :12].square().mean(-1)
                  - 0.02 * self.action[:, 12:].square().mean(-1))
        if self.stage.speed == 0:
            reward -= drift.square()
        reward += 10.0 * success.float() - 20.0 * failure.float()
        reward = torch.nan_to_num(reward, nan=-20, posinf=-20, neginf=-20).clamp(-100, 20)

        # Finite curriculum horizons are terminal tasks, not arbitrary truncated rollouts.
        # PPO still bootstraps its own 32-step collection boundaries.
        extras = {"time_outs": torch.zeros_like(dones),
                  "success": success.clone(), "failure": failure.clone(), "glitch": glitch.clone(),
                  "distance": distance.clone(), "speed_rmse": speed_rmse.clone(),
                  "mean_yaw": mean_yaw.clone(), "mean_tilt": mean_tilt.clone(),
                  "episode_steps": self.steps.clone(), "push_count": self.push_count.clone()}
        obs = self.get_observations()
        idx = dones.nonzero(as_tuple=False).flatten()
        if idx.numel():
            self._reset_idx(idx)
            # Fresh kinematics for reset observations; keep non-reset observations at the
            # referee's usual last-substep timing rather than mixing stale pre-reset frames.
            mjw.forward(self.m, self.d)
            reset_obs = self.get_observations()
            for key in obs.keys():
                obs[key][idx] = reset_obs[key][idx]
        return obs, reward, dones, extras

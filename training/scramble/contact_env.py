"""Physical box navigation and arm-assisted pushing with the submission interface."""
import math

import mujoco_warp as mjw
import torch
import warp as wp

from training.contact_curriculum import CURRICULA, PUSH_REWARD, boxes_for, scene
from . import contract as C
from .base_env import ScrambleSprintEnv
from .box_rays import BoxRays


class ContactEnv(ScrambleSprintEnv):
    def __init__(self, family, stage=0, num_envs=1024, seed=23, evaluation=False):
        self.family, self.stage_index = family, stage
        self.stage = CURRICULA[family][stage]
        self.pushing = family == "pushing_arm_support"
        self.evaluation = evaluation
        self.force_empty = False
        self.box_specs = boxes_for(self.stage, self.pushing)
        super().__init__(num_envs=num_envs, seed=seed, max_steps=round(self.stage.seconds / C.CTRL_DT),
                         wind_max=self.stage.wind, friction_range=(0.8, 1.0),
                         njmax=512, nacon_per_world=160, mempool_reserve_gib=2,
                         scene_xml=scene(self.stage, self.pushing))
        self.sensor_forces = wp.to_torch(self.d.sensordata).reshape(num_envs, 4, 3)
        self.start_position = torch.zeros(num_envs, 2, device=self.device)
        self.initial_box = torch.zeros(num_envs, 2, device=self.device)
        self.arm_contact_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.goal_hold = torch.zeros_like(self.arm_contact_steps)
        self.max_displacement = torch.zeros(num_envs, device=self.device)
        self.last_proximity = torch.zeros(num_envs, device=self.device)
        self.furthest_box_x = torch.zeros(num_envs, device=self.device)
        self.retention = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.reset_all()

    def make_rays(self):
        self.box_qadr = [self.mjm.joint(f"box_joint_{i}").qposadr[0] for i in range(self.stage.count)]
        self.box_bids = [self.mjm.body(f"box_{i}").id for i in range(self.stage.count)]
        return BoxRays(self)

    def _reset_idx(self, idx):
        super()._reset_idx(idx)
        n = idx.numel()
        if not n:
            return
        yaw = (torch.rand(n, device=self.device) * 2 - 1) * 0.1
        self.qpos[idx, 3] = torch.cos(yaw / 2)
        self.qpos[idx, 4:6] = 0
        self.qpos[idx, 6] = torch.sin(yaw / 2)
        self.qpos[idx, 1] = (torch.rand(n, device=self.device) * 2 - 1) * 0.15
        empty = torch.zeros(n, dtype=torch.bool, device=self.device) if self.evaluation else (
            torch.rand(n, device=self.device) < 0.15)
        if self.force_empty:
            empty[:] = True
        for i, (adr, box) in enumerate(zip(self.box_qadr, self.box_specs)):
            xy = torch.tensor([box["x"], box["y"]], device=self.device).expand(n, 2).clone()
            xy += (torch.rand(n, 2, device=self.device) * 2 - 1) * self.stage.spawn_jitter
            # Empty-room retention episodes park the boxes beyond the local practice course.
            xy[:, 0] = torch.where(empty, 25.0 + i * 1.5, xy[:, 0])
            self.qpos[idx, adr:adr + 2] = xy
            self.qpos[idx, adr + 2] = C.PLINTH_TOP + box["half_height"] + 0.002
            angle = (torch.rand(n, device=self.device) * 2 - 1) * 0.20
            self.qpos[idx, adr + 3] = torch.cos(angle / 2)
            self.qpos[idx, adr + 4:adr + 6] = 0
            self.qpos[idx, adr + 6] = torch.sin(angle / 2)
        for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied"):
            wp.to_torch(getattr(self.d, name))[idx] = 0
        self.target[idx] = self.default_angles
        if hasattr(self, "start_position"):
            self.start_position[idx] = self.qpos[idx, :2]
            self.initial_box[idx] = self.qpos[idx, self.box_qadr[0]:self.box_qadr[0] + 2]
            self.furthest_box_x[idx] = self.initial_box[idx, 0]
            self.retention[idx] = empty
            for name in ("arm_contact_steps", "goal_hold", "max_displacement", "last_proximity"):
                getattr(self, name)[idx] = 0

    def reset_all(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.forward(self.m, self.d)
        self.last_proximity.copy_(self._proximity())
        return self.get_observations()

    def _wrist_surface_distance(self):
        """Distance to the nearest point on the moving, rotated target box."""
        center = self.xpos[:, self.box_bids[0]]
        rotation = self.xmat[:, self.box_bids[0]]
        local = torch.einsum("nwi,nij->nwj", self.xpos[:, self.wrists] - center[:, None], rotation)
        box = self.box_specs[0]
        half = local.new_tensor([box["half"], box["half"], box["half_height"]])
        return (local.abs() - half).clamp(min=0).norm(dim=-1).amin(-1)

    def _proximity(self):
        return torch.exp(-PUSH_REWARD["potential_decay"] * self._wrist_surface_distance())

    def _privileged(self):
        return torch.cat([super()._privileged(),
                          (1 - self.steps.float() / self.max_episode_length)[:, None],
                          torch.full((self.num_envs, 1), 0.8, device=self.device)], -1)

    def step(self, actions):
        invalid = ~torch.isfinite(actions).all(-1)
        self.prev_action.copy_(self.action)
        self.action.copy_(torch.nan_to_num(actions).clamp(-10, 10))
        self.target.copy_(self.default_angles + self.action * C.ACTION_SCALE)
        self._run_substeps()
        self.steps += 1
        q, v = self.qpos, self.qvel
        glitch = (~torch.isfinite(q).all(-1) | ~torch.isfinite(v).all(-1)
                  | (v.abs().amax(-1) > C.QVEL_GLITCH_LIMIT) | invalid)
        R, yaw = self._rot_rows()
        ground = self.rays.ground_z(q[:, 0], q[:, 1])
        fell = (R[:, 2, 2] < C.UPRIGHT_MIN) | (q[:, 2] - ground < C.FALL_CLEARANCE)
        failure = fell | (q[:, 1].abs() > C.TRACK_HALF_W) | glitch
        previous_max = self.max_x.clone()
        # Preserve regular buffers across inference rollouts and ordinary resets.
        self.max_x.copy_(torch.maximum(self.max_x, torch.nan_to_num(q[:, 0], nan=C.START_X)))
        progress_speed = ((self.max_x - previous_max) / C.CTRL_DT).clamp(0, 1.2)

        # These forces come from actual contacts involving box 0 and wrists/forearms.
        touching = self.sensor_forces.norm(dim=-1).amax(-1) > 1.0
        old_contact = self.arm_contact_steps.clone()
        self.arm_contact_steps += touching.long()
        box_xy = q[:, self.box_qadr[0]:self.box_qadr[0] + 2]
        old_displacement = self.max_displacement.clone()
        # Credit only NEW forward movement during real arm contact. Leg-only pushes,
        # later coasting, and repeatedly moving the box back and forth cannot earn it.
        novel_push = (box_xy[:, 0] - self.furthest_box_x).clamp(min=0)
        self.furthest_box_x.copy_(torch.maximum(self.furthest_box_x, box_xy[:, 0]))
        self.max_displacement.add_(novel_push * touching * ~self.retention)
        touched_enough = self.arm_contact_steps >= self.stage.contact_steps
        displaced_enough = self.max_displacement >= self.stage.push_distance
        skill_met = (touched_enough & displaced_enough) | self.retention
        position_met = (q[:, 0] >= self.stage.goal_x) | (self.stage.interaction_only & ~self.retention)
        reached = position_met & skill_met & (R[:, 2, 2] > 0.85) & ~failure
        self.goal_hold.copy_(torch.where(reached, self.goal_hold + 1, torch.zeros_like(self.goal_hold)))
        success = self.goal_hold >= 25  # remain upright beyond the obstacle for half a second
        dones = success | failure | (self.steps >= self.max_episode_length)

        tilt_xy = R[:, 2, :2].square().sum(-1)
        reward = (1.5 * progress_speed + 0.25 * torch.exp(-tilt_xy / 0.15)
                  + 0.15 * torch.exp(-yaw.square() / 0.5)
                  - 0.15 * (q[:, 1].abs() - 2.4).clamp(min=0).square()
                  - 0.02 * (self.action - self.prev_action).square().mean(-1)
                  - 0.005 * self.action[:, :12].square().mean(-1)
                  - (0.002 if self.pushing else 0.01) * self.action[:, 12:].square().mean(-1)
                  - 0.15 * (v[:, 0] - 1.2).clamp(min=0).square())
        if self.pushing:
            cfg = PUSH_REWARD
            proximity = self._proximity()
            # Discount-consistent potential; initialize from reset geometry and zero
            # terminal potential so resets and holding a near-box pose cannot farm it.
            potential_reward = cfg["potential_weight"] * (
                cfg["gamma"] * torch.where(dones, 0.0, proximity) - self.last_proximity)
            self.last_proximity.copy_(proximity)
            contact_milestone = (old_contact < self.stage.contact_steps) & touched_enough & ~self.retention
            new_contacts = self.arm_contact_steps.clamp(max=self.stage.contact_steps) - old_contact.clamp(max=self.stage.contact_steps)
            forward = (q[:, 0].clamp(max=self.stage.goal_x) - previous_max.clamp(max=self.stage.goal_x)).clamp(min=0)
            onward = forward * skill_met * (not self.stage.interaction_only)
            # Replace the sprint objective in interaction episodes. Keep the existing
            # walking reward in the 15% empty-room retention episodes.
            interaction_reward = (
                potential_reward + cfg["contact_step"] * new_contacts
                + cfg["contact_milestone"] * contact_milestone
                + cfg["push_per_meter"] * (self.max_displacement - old_displacement).clamp(max=0.03)
                + cfg["onward_per_meter"] * onward.clamp(max=0.03)
                - cfg["time_cost"]
                - 0.25 * (1 - torch.exp(-tilt_xy / 0.15))
                - 0.15 * (1 - torch.exp(-yaw.square() / 0.5))
                - 0.02 * (self.action - self.prev_action).square().mean(-1)
                - 0.005 * self.action[:, :12].square().mean(-1)
                - 0.002 * self.action[:, 12:].square().mean(-1)
                - 0.15 * (q[:, 1].abs() - 2.4).clamp(min=0).square()
                - 0.15 * (v[:, 0] - 1.2).clamp(min=0).square()
                - cfg["timeout_penalty"] * ((self.steps >= self.max_episode_length) & ~success & ~failure))
            reward = torch.where(self.retention, reward, interaction_reward)
        reward += ((PUSH_REWARD["success_bonus"] if self.pushing else 30) * success.float()
                   - (PUSH_REWARD["failure_penalty"] if self.pushing else 20) * failure.float())
        reward = torch.nan_to_num(reward, nan=-20, posinf=-20, neginf=-20).clamp(-100, 40)
        extras = {"time_outs": torch.zeros_like(dones), "success": success.clone(),
                  "failure": failure.clone(), "glitch": glitch.clone(),
                  "distance": torch.nan_to_num(q[:, 0] - self.start_position[:, 0]).clone(),
                  "arm_contact_steps": self.arm_contact_steps.clone(),
                  "box_displacement": self.max_displacement.clone(), "episode_steps": self.steps.clone(),
                  "contact_rate": self.arm_contact_steps > 0,
                  "push_rate": displaced_enough.clone(),
                  "wrist_distance": self._wrist_surface_distance(),
                  "retention": self.retention.clone()}
        obs = self.get_observations()
        idx = dones.nonzero(as_tuple=False).flatten()
        if idx.numel():
            self._reset_idx(idx)
            mjw.forward(self.m, self.d)
            self.last_proximity[idx] = self._proximity()[idx]
            fresh = self.get_observations()
            for key in obs.keys():
                obs[key][idx] = fresh[key][idx]
        return obs, reward, dones, extras

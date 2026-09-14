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
    def __init__(self, family, stage=0, num_envs=1024, seed=23, evaluation=False, stage_config=None):
        self.family, self.stage_index = family, stage
        self.stage = stage_config or CURRICULA[family][stage]
        self.pushing = family == "pushing_arm_support"
        self.evaluation = evaluation
        self.force_empty = False
        self.box_specs = boxes_for(self.stage, self.pushing)
        super().__init__(num_envs=num_envs, seed=seed, max_steps=round(self.stage.seconds / C.CTRL_DT),
                         wind_max=self.stage.wind, friction_range=(0.8, 1.0),
                         njmax=512, nacon_per_world=160, mempool_reserve_gib=2,
                         scene_xml=scene(self.stage, self.pushing))
        self.sensor_forces = wp.to_torch(self.d.sensordata).reshape(num_envs, -1, 3)
        self.start_position = torch.zeros(num_envs, 2, device=self.device)
        self.initial_box = torch.zeros(num_envs, 2, device=self.device)
        self.arm_contact_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.foot_contact_steps = torch.zeros_like(self.arm_contact_steps)
        self.support_steps = torch.zeros_like(self.arm_contact_steps)
        self.support_streak = torch.zeros_like(self.arm_contact_steps)
        self.goal_hold = torch.zeros_like(self.arm_contact_steps)
        self.max_displacement = torch.zeros(num_envs, device=self.device)
        self.last_proximity = torch.zeros(num_envs, device=self.device)
        self.furthest_box_x = torch.zeros(num_envs, device=self.device)
        self.retention = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.reset_all()

    def make_rays(self):
        self.box_qadr = [self.mjm.joint(f"box_joint_{i}").qposadr[0] for i in range(self.stage.count)]
        self.box_bids = [self.mjm.body(f"box_{i}").id for i in range(self.stage.count)]
        self.feet = [self.mjm.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.active_box = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.world_ids = torch.arange(self.num_envs, device=self.device)
        self.box_adr_tensor = torch.tensor(self.box_qadr, device=self.device)
        self.box_bid_tensor = torch.tensor(self.box_bids, device=self.device)
        return BoxRays(self)

    def _box_xy(self):
        adr = self.box_adr_tensor[self.active_box]
        return torch.stack((self.qpos[self.world_ids, adr], self.qpos[self.world_ids, adr+1]), -1)

    def _box_pose(self):
        bids = self.box_bid_tensor[self.active_box]
        return self.xpos[self.world_ids, bids], self.xmat[self.world_ids, bids]

    def _contact_forces(self):
        if self.stage.mode == "hand":
            return self.sensor_forces
        return self.sensor_forces.reshape(self.num_envs, self.stage.count, 6, 3)[self.world_ids, self.active_box]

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
        self.active_box[idx] = (torch.randint(0, 2, (n,), device=self.device)
                                if self.stage.mode == "choice" else 0)
        for i, (adr, box) in enumerate(zip(self.box_qadr, self.box_specs)):
            xy = torch.tensor([box["x"], box["y"]], device=self.device).expand(n, 2).clone()
            if self.stage.mode == "choice":
                xy[:, 0], xy[:, 1] = self.stage.box_x, 0.0
            xy += (torch.rand(n, 2, device=self.device) * 2 - 1) * self.stage.spawn_jitter
            # Empty-room retention episodes park the boxes beyond the local practice course.
            parked = empty | ((self.active_box[idx] != i) if self.stage.mode == "choice" else False)
            xy[:, 0] = torch.where(parked, 25.0 + i * 1.5, xy[:, 0])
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
            self.initial_box[idx] = self._box_xy()[idx]
            self.furthest_box_x[idx] = self.initial_box[idx, 0]
            self.retention[idx] = empty
            for name in ("arm_contact_steps", "foot_contact_steps", "support_steps", "support_streak", "goal_hold", "max_displacement", "last_proximity"):
                getattr(self, name)[idx] = 0

    def reset_all(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.forward(self.m, self.d)
        self.last_proximity.copy_(self._proximity())
        return self.get_observations()

    def _wrist_surface_distance(self, feet=False):
        """Distance to the nearest point on the moving, rotated target box."""
        center, rotation = self._box_pose()
        local = torch.einsum("nwi,nij->nwj", self.xpos[:, self.feet if feet else self.wrists] - center[:, None], rotation)
        box = self.box_specs[0]
        half = local.new_tensor([box["half"], box["half"], box["half_height"]])
        return (local.abs() - half).clamp(min=0).norm(dim=-1).amin(-1)

    def _proximity(self):
        if self.stage.mode == "choice":
            return torch.zeros(self.num_envs, device=self.device)
        return torch.exp(-PUSH_REWARD["potential_decay"] * self._wrist_surface_distance(feet=self.stage.mode in ("foot", "step")))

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
        forces = self._contact_forces().norm(dim=-1)
        arm_touch = forces[:, :4].amax(-1) > 1.0
        foot_touch = (forces[:, 4:].amax(-1) > 1.0 if self.stage.mode != "hand" else torch.zeros_like(arm_touch))
        touching = foot_touch if self.stage.mode == "foot" else arm_touch | foot_touch if self.stage.mode == "choice" else arm_touch
        contacts = self.foot_contact_steps if self.stage.mode == "foot" else self.arm_contact_steps
        old_contact = contacts.clone()
        self.arm_contact_steps += arm_touch.long()
        self.foot_contact_steps += foot_touch.long()
        box_xy = self._box_xy()
        old_displacement = self.max_displacement.clone()
        # Credit only NEW forward movement during real arm contact. Leg-only pushes,
        # later coasting, and repeatedly moving the box back and forth cannot earn it.
        novel_push = (box_xy[:, 0] - self.furthest_box_x).clamp(min=0)
        self.furthest_box_x.copy_(torch.maximum(self.furthest_box_x, box_xy[:, 0]))
        self.max_displacement.add_(novel_push * touching * ~self.retention)
        touched_enough = contacts >= self.stage.contact_steps
        displaced_enough = self.max_displacement >= self.stage.push_distance
        skill_met = (touched_enough & displaced_enough) | self.retention
        old_support = self.support_steps.clone()
        if self.stage.mode == "step":
            center, box_rotation = self._box_pose()
            foot_local = torch.einsum("nwi,nij->nwj", self.xpos[:, self.feet] - center[:, None], box_rotation)
            box = self.box_specs[0]
            on_top = ((foot_local[:, :, :2].abs() <= box["half"] + 0.04).all(-1)
                      & (foot_local[:, :, 2] >= box["half_height"] + 0.01)
                      & (forces[:, 4:] > 20))
            supporting = on_top.any(-1) & (box_rotation[:, 2, 2] > 0.95) & ~failure
            self.support_streak.copy_(torch.where(supporting, self.support_streak + 1, 0))
            self.support_steps.copy_(torch.maximum(self.support_steps, self.support_streak))
            skill_met = (self.support_steps >= self.stage.support_steps) | self.retention
        elif self.stage.mode == "choice":
            skill_met = torch.ones_like(skill_met)  # traversal, not compulsory probing/pushing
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
            new_contacts = contacts.clamp(max=self.stage.contact_steps) - old_contact.clamp(max=self.stage.contact_steps)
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
            if self.stage.mode in ("step", "choice"):
                # Shape bounded progress to the exit; do not require displacing stable footing.
                interaction_reward += cfg["traversal_per_meter"] * forward.clamp(max=0.03)
                interaction_reward -= cfg["onward_per_meter"] * onward.clamp(max=0.03)
                interaction_reward -= cfg["push_per_meter"] * (self.max_displacement-old_displacement).clamp(max=0.03)
                interaction_reward += cfg["support_step"] * (self.support_steps.clamp(max=self.stage.support_steps) - old_support.clamp(max=self.stage.support_steps))
            reward = torch.where(self.retention, reward, interaction_reward)
        reward += ((PUSH_REWARD["success_bonus"] if self.pushing else 30) * success.float()
                   - (PUSH_REWARD["failure_penalty"] if self.pushing else 20) * failure.float())
        reward = torch.nan_to_num(reward, nan=-20, posinf=-20, neginf=-20).clamp(-100, 40)
        extras = {"time_outs": torch.zeros_like(dones), "success": success.clone(),
                  "failure": failure.clone(), "glitch": glitch.clone(),
                  "distance": torch.nan_to_num(q[:, 0] - self.start_position[:, 0]).clone(),
                  "arm_contact_steps": self.arm_contact_steps.clone(),
                  "foot_contact_steps": self.foot_contact_steps.clone(), "support_steps": self.support_steps.clone(),
                  "foot_contact_rate": self.foot_contact_steps > 0,
                  "support_rate": self.support_steps >= max(1, self.stage.support_steps),
                  "heavy_box": self.active_box == 1,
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

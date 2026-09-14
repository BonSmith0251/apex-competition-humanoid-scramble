"""First no-hand learning pilot: disturbed walking with 8 cm step rehearsal.

Small practice scene, not the original 24 m benchmark. Actor contract unchanged.
"""
from dataclasses import asdict, dataclass
import xml.etree.ElementTree as ET
import re

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from training.contact_curriculum import ContactStage, scene
from . import contract as C
from .base_env import ScrambleSprintEnv
from .box_rays import BoxRays


@dataclass(frozen=True)
class PilotStage:
    name: str = "no_hand_walk_recover_pilot"
    seconds: float = 14
    pass_rate: float = .95
    push_dv: float = .10
    wind: float = 1
    yaw: float = .20


STAGE = PilotStage()
REWARD = dict(version=1, progress_per_meter=8, step_support_total=5,
              completion=30, failure=20, time_cost=.01, strict_contact_n=1e-6)


def practice_xml():
    stage = ContactStage("retained_step_8cm", 1, .08, .60, 1200, 1.2, 14, 1, .90,
                         box_x=0, spawn_jitter=.04, mode="step", support_steps=5)
    # MuJoCo accepts the vendored XML's double-hyphen comments; ElementTree does not.
    tree = ET.fromstring(re.sub(r'<!--.*?-->', '', scene(stage, True), flags=re.S))
    tree.remove(tree.find("sensor"))
    sensor = ET.SubElement(tree, "sensor")
    # Enumerate every environmental geom, including floor, boundaries and parked
    # objects. Body/geom selectors exclude robot self-contact by construction.
    world_geoms = []
    for index, geom in enumerate(tree.iter("geom")):
        if geom.get("group") == str(C.WORLD_GROUP):
            if not geom.get("name"):
                geom.set("name", f"nohand_world_{index}")
            world_geoms.append(geom.get("name"))
    for limb in ("left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link"):
        for geom in world_geoms:
            ET.SubElement(sensor, "contact", name=f"nohand_{limb}_{geom}", body1=limb,
                          geom2=geom, data="force", reduce="maxforce", num="1")
    for side in ("left", "right"):
        ET.SubElement(sensor, "contact", name=f"foot_{side}", body1=f"{side}_ankle_roll_link",
                      body2="box_0", data="force", reduce="netforce")
    return ET.tostring(tree, encoding="unicode")


@wp.kernel
def accumulate_contacts(sensors: wp.array2d(dtype=wp.float32),
                        count: int, peak: wp.array(dtype=wp.float32),
                        impulse: wp.array(dtype=wp.float32)):
    world = wp.tid()
    maximum = float(0)
    total = float(0)
    for i in range(count):
        force = wp.length(wp.vec3(sensors[world, 3*i], sensors[world, 3*i+1], sensors[world, 3*i+2]))
        maximum = wp.max(maximum, force)
        total += force
    peak[world] = wp.max(peak[world], maximum)
    impulse[world] += total * 0.002


class NoHandEnv(ScrambleSprintEnv):
    def __init__(self, num_envs=1024, seed=41, evaluation=False):
        self.family, self.stage_index, self.stage = "no_hand_pilot", 0, STAGE
        self.evaluation, self.eval_task = evaluation, "walking"
        self.hand_peak = wp.zeros(num_envs, dtype=wp.float32, device="cuda")
        self.hand_impulse = wp.zeros(num_envs, dtype=wp.float32, device="cuda")
        super().__init__(num_envs=num_envs, seed=seed, max_steps=round(STAGE.seconds/C.CTRL_DT),
                         friction_range=(.8, 1), wind_max=STAGE.wind,
                         scene_xml=practice_xml(), njmax=512, nacon_per_world=160, mempool_reserve_gib=2)
        self.peak = wp.to_torch(self.hand_peak)
        self.impulse = wp.to_torch(self.hand_impulse)
        self.forces = wp.to_torch(self.d.sensordata).reshape(num_envs, -1, 3)
        self.task = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.hold = torch.zeros_like(self.task)
        self.support_streak = torch.zeros_like(self.task)
        self.support_max = torch.zeros_like(self.task)
        self.push_count = torch.zeros_like(self.task)
        self.ever_contact = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.reward_totals = torch.zeros(num_envs, 3, device=self.device)
        self.reset_all()

    def make_rays(self):
        self.box_adr = int(self.mjm.joint("box_joint_0").qposadr[0])
        self.box_body = self.mjm.body("box_0").id
        self.feet = [self.mjm.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.hand_sensor_count = self.mjm.nsensor-2
        return BoxRays(self)

    def after_physics_step(self):
        wp.launch(accumulate_contacts, dim=self.num_envs,
                  inputs=[self.d.sensordata, self.hand_sensor_count, self.hand_peak, self.hand_impulse])

    def _reset_idx(self, idx):
        super()._reset_idx(idx)
        if not hasattr(self, "task") or not idx.numel():
            return
        n = idx.numel()
        draw = torch.rand(n, device=self.device)
        # 60% current walking/recovery, 30% stepping, 10% harder recovery.
        task = torch.where(draw < .6, 0, torch.where(draw < .9, 1, 2))
        if self.evaluation:
            task[:] = {"walking": 0, "step": 1, "hard": 2}[self.eval_task]
        self.task[idx] = task
        yaw_bound = torch.where(task == 2, .35, STAGE.yaw)
        yaw = (torch.rand(n, device=self.device)*2-1)*yaw_bound
        self.qpos[idx, 3] = torch.cos(yaw/2)
        self.qpos[idx, 4:6] = 0
        self.qpos[idx, 6] = torch.sin(yaw/2)
        self.qpos[idx, 1] = (torch.rand(n, device=self.device)*2-1)*.10
        adr = self.box_adr
        self.qpos[idx, adr] = torch.where(task == 1, (torch.rand(n, device=self.device)*2-1)*.04, 30)
        self.qpos[idx, adr+1] = 0
        self.qpos[idx, adr+2] = C.PLINTH_TOP+.042
        self.qpos[idx, adr+3:adr+7] = torch.tensor([1.,0.,0.,0.], device=self.device)
        for name in ("hold", "support_streak", "support_max", "push_count", "ever_contact"):
            getattr(self, name)[idx] = 0
        self.peak[idx] = self.impulse[idx] = 0
        self.reward_totals[idx] = 0
        wp.to_torch(self.d.overflow)[idx] = 0
        for name in ("qacc_warmstart", "qfrc_applied", "xfrc_applied"):
            wp.to_torch(getattr(self.d, name))[idx] = 0
        self.target[idx] = self.default_angles

    def reset_all(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        mjw.forward(self.m, self.d)
        return self.get_observations()

    def _privileged(self):
        return torch.cat([super()._privileged(), (1-self.steps.float()/self.max_episode_length)[:,None],
                          (self.task.float()/2)[:,None]], -1)

    def step(self, actions):
        pushed = (self.steps > 0) & (self.steps % 150 == 0) & (self.task != 1)
        magnitude = torch.where(self.task == 2, .20, STAGE.push_dv)
        self.qvel[:, :2] += (torch.rand(self.num_envs, 2, device=self.device)*2-1)*magnitude[:,None]*pushed[:,None]
        self.push_count += pushed.long()
        invalid = ~torch.isfinite(actions).all(-1)
        self.prev_action.copy_(self.action)
        self.action.copy_(torch.nan_to_num(actions).clamp(-10,10))
        self.target.copy_(self.default_angles+self.action*C.ACTION_SCALE)
        self.peak.zero_()
        self._run_substeps()
        self.steps += 1
        q, v = self.qpos, self.qvel
        rotation, yaw = self._rot_rows()
        glitch = (invalid | ~torch.isfinite(q).all(-1) | ~torch.isfinite(v).all(-1)
                  | (v.abs().amax(-1)>C.QVEL_GLITCH_LIMIT) | (wp.to_torch(self.d.overflow)!=0))
        fell = (rotation[:,2,2]<C.UPRIGHT_MIN) | (q[:,2]-self.rays.ground_z(q[:,0],q[:,1])<C.FALL_CLEARANCE)
        contact = self.peak > REWARD["strict_contact_n"]
        self.ever_contact |= contact
        failure = fell | (q[:,1].abs()>C.TRACK_HALF_W) | glitch | contact
        goal = torch.where(self.task==1, 1.2, 8.)
        previous = self.max_x.clone()
        self.max_x.copy_(torch.maximum(previous, torch.nan_to_num(q[:,0],nan=C.START_X)))
        forward = (self.max_x.minimum(goal)-previous.minimum(goal)).clamp(0,.03)
        old_support = self.support_max.clone()
        center, box_rotation = self.xpos[:,self.box_body], self.xmat[:,self.box_body]
        local = torch.einsum('nwi,nij->nwj',self.xpos[:,self.feet]-center[:,None],box_rotation)
        on_top = (local[:,:,:2].abs()<=.34).all(-1) & (local[:,:,2]>=.05) & (self.forces[:,-2:].norm(dim=-1)>20)
        supported = on_top.any(-1) & (box_rotation[:,2,2]>.95) & ~failure & (self.task==1)
        self.support_streak.copy_(torch.where(supported,self.support_streak+1,0))
        self.support_max.copy_(torch.maximum(self.support_max,self.support_streak))
        skill = (self.task!=1) | (self.support_max>=5)
        reached = (q[:,0]>=goal) & skill & (rotation[:,2,2]>.85) & ~failure
        self.hold.copy_(torch.where(reached,self.hold+1,0))
        success = self.hold>=26
        timeout = self.steps>=self.max_episode_length
        done = success | failure | timeout
        progress_reward = REWARD['progress_per_meter']*forward
        support_reward = (self.support_max.clamp(max=5)-old_support.clamp(max=5)).float()
        costs = (REWARD['time_cost']+.05*(1-rotation[:,2,2]).clamp(0,2)
                 +.02*(self.action-self.prev_action).square().mean(-1)
                 +.005*self.action.square().mean(-1)
                 +.05*(v[:,0]-1.6).clamp(min=0).square())
        reward = progress_reward+support_reward-costs+30*success-20*failure-5*(timeout & ~success & ~failure)
        self.reward_totals.add_(torch.stack((progress_reward,support_reward,costs),-1))
        reward = torch.nan_to_num(reward,nan=-20,posinf=-20,neginf=-20).clamp(-100,40)
        extras = {'time_outs':torch.zeros_like(done),'success':success.clone(),'failure':failure.clone(),
                  'glitch':glitch.clone(),'distance':(self.max_x-C.START_X).clone(),
                  'episode_steps':self.steps.clone(),'any_hand_contact':self.ever_contact.clone(),
                  'hand_peak_force_n':self.peak.clone(),'hand_impulse_ns':self.impulse.clone(),
                  'support_steps':self.support_max.clone(),'push_count':self.push_count.clone(),
                  'progress_reward':progress_reward,'support_reward':support_reward,'costs':costs,
                  'episode_progress_reward':self.reward_totals[:,0].clone(),
                  'episode_support_reward':self.reward_totals[:,1].clone(),
                  'episode_costs':self.reward_totals[:,2].clone()}
        obs = self.get_observations()
        idx = done.nonzero(as_tuple=False).flatten()
        if idx.numel():
            self._reset_idx(idx)
            mjw.forward(self.m,self.d)
            fresh = self.get_observations()
            for key in obs.keys():
                obs[key][idx] = fresh[key][idx]
        return obs,reward,done,extras


def settings():
    return [asdict(STAGE)]

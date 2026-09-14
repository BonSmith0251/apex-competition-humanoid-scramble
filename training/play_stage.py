"""Run a saved contact-stage actor in the native MuJoCo GUI using CPU physics."""
import argparse
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from training.contact_curriculum import ContactStage, boxes_for, scene
from training.export_onnx import CompetitionPolicy
from training.queue_training import ROOT, write_json
from training.scramble import contract as C


class Player:
    def __init__(self, checkpoint, seed):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        info = saved["infos"]
        self.stage_index = info["stage"]
        self.stage = ContactStage(**info["curriculum"][self.stage_index])
        if self.stage.mode not in ("foot", "hand"):
            raise ValueError("This viewer currently supports hand-contact and foot-nudging checkpoints")
        weights = saved["model_state_dict"]
        self.policy = CompetitionPolicy()
        self.policy.rnn.load_state_dict({k.removeprefix("memory_a.rnn."): v for k, v in weights.items() if k.startswith("memory_a.rnn.")})
        self.policy.actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights.items() if k.startswith("actor.")})
        assert self.policy.load_normalizer(weights)
        self.policy.eval()
        self.rng = np.random.default_rng(seed)
        self.boxes = boxes_for(self.stage, True)
        model = mujoco.MjModel.from_xml_string(scene(self.stage, True), C.mesh_assets())
        model.opt.timestep, model.opt.density = C.PHYS_DT, C.AIR_DENSITY
        C.ref_sim._make_surface_friction_authoritative(model)
        with patch.object(C.ref_sim, "_round_scene", return_value=(model, [], [])):
            self.sim = C.ref_sim.ParkourSim(C.ref_sim.instance_spec(0, 1, seed, wind_max=0))
        self.episode = 0
        self.reset()

    def reset(self):
        sim, rng, stage = self.sim, self.rng, self.stage
        self.episode += 1
        sim.reset()
        q, v = sim.data.qpos, sim.data.qvel
        q[:29] = sim.model.qpos0[:29]
        q[0], q[2], q[3] = C.START_X, C.PLINTH_TOP + .793, 1
        q[sim._qadr] = C.DEFAULT_ANGLES
        q[:29] += rng.uniform(-C.RESET_NOISE, C.RESET_NOISE, 29)
        v[:28] = rng.uniform(-C.RESET_NOISE, C.RESET_NOISE, 28)
        yaw = rng.uniform(-.1, .1)
        q[3:7] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        q[1] = rng.uniform(-.15, .15)
        for i, box in enumerate(self.boxes):
            adr = sim.model.joint(f"box_joint_{i}").qposadr[0]
            q[adr:adr+2] = [box["x"], box["y"]] + rng.uniform(-stage.spawn_jitter, stage.spawn_jitter, 2)
            q[adr+2] = C.PLINTH_TOP + box["half_height"] + .002
            angle = rng.uniform(-.2, .2)
            q[adr+3:adr+7] = [math.cos(angle/2), 0, 0, math.sin(angle/2)]
        mu = rng.uniform(.8, 1)
        for gid in range(sim.model.ngeom):
            if (mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(C.GEOM_PREFIX):
                sim.model.geom_friction[gid, 0] = mu
        speed, angle = rng.uniform(0, stage.wind), rng.uniform(-math.pi, math.pi)
        sim.model.opt.wind[:] = [speed * math.cos(angle), speed * math.sin(angle), 0]
        mujoco.mj_forward(sim.model, sim.data)
        self.box_adr = sim.model.joint("box_joint_0").qposadr[0]
        self.furthest = float(q[self.box_adr])
        self.displacement = 0.0
        self.contacts = self.hold = 0
        self.reason = None
        self.memory = torch.zeros(1, C.STATE_DIM)
        self.obs = sim._obs()

    @torch.no_grad()
    def step(self):
        action, self.memory = self.policy(torch.from_numpy(self.obs[None]), self.memory)
        result = self.sim.step(action.numpy()[0], max_steps=round(self.stage.seconds / C.CTRL_DT))
        self.obs = result.obs
        forces = self.sim.data.sensordata.reshape(-1, 3)
        contact = np.linalg.norm(forces[4:6] if self.stage.mode == "foot" else forces[:4], axis=1).max() > 1
        self.contacts += int(contact)
        x = float(self.sim.data.qpos[self.box_adr])
        if contact:
            self.displacement += max(0, x-self.furthest)
        self.furthest = max(self.furthest, x)
        upright = self.sim.data.xmat[self.sim._pelvis].reshape(3, 3)[2, 2] > .85
        skill = self.contacts >= self.stage.contact_steps and self.displacement >= self.stage.push_distance
        position = self.stage.interaction_only or self.sim.data.qpos[0] >= self.stage.goal_x
        failure = result.terminal_reason in ("fell", "out_of_bounds", "physics_glitch")
        self.hold = self.hold + 1 if skill and position and upright and not failure else 0
        self.reason = "success" if self.hold >= 25 else result.terminal_reason
        return self.reason


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=200023)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--check", action="store_true", help="Run three complete episodes without a GUI")
    parser.add_argument("--status-dir", type=Path, default=ROOT / "out" / "stage1_viewer")
    args = parser.parse_args()
    if not 0 < args.speed <= 10:
        parser.error("Speed must be in (0, 10]")
    torch.set_num_threads(1)
    player = Player(args.checkpoint, args.seed)
    print(f"Playing stage {player.stage_index+1}: {player.stage.name} from {args.checkpoint}", flush=True)
    if args.check:
        for _ in range(3):
            while player.step() is None:
                pass
            print(json.dumps({"episode": player.episode, "result": player.reason, "contacts": player.contacts,
                              "displacement": player.displacement, "steps": player.sim.steps}), flush=True)
            assert player.reason != "physics_glitch"
            player.reset()
        return
    import mujoco.viewer
    control = {"paused": False, "reset": False, "speed": args.speed}

    def key(code):
        if code == 32:
            control["paused"] = not control["paused"]
        elif code in (82, 78, 259):  # R / N / Backspace
            control["reset"] = True
        elif code == 83:  # S
            control["speed"] = .25 if control["speed"] >= 1 else 1

    sim = player.sim
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=key) as viewer:
        viewer.cam.lookat[:] = [player.stage.box_x-.25, 0, C.PLINTH_TOP+.35]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.2, 135, -22
        deadline, last_status, reset_at = time.monotonic(), 0, None
        while viewer.is_running():
            now = time.monotonic()
            if control["reset"] or (reset_at is not None and now >= reset_at and not control["paused"]):
                player.reset()
                control["reset"], reset_at = False, None
            if not control["paused"] and player.reason is None:
                if player.step() is not None:
                    print(f"Episode {player.episode}: {player.reason}; contact={player.contacts}, moved={player.displacement:.3f} m", flush=True)
                    reset_at = time.monotonic() + 1.5
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"Stage {player.stage_index+1}: {player.stage.name}\nEpisode {player.episode} | {control['speed']}x\n{player.reason or ('Paused' if control['paused'] else 'Playing')}\n{player.stage.mode} contacts: {player.contacts} | moved: {player.displacement:.3f} m\nSpace: pause | R: restart | S: slow motion", ""))
            viewer.sync()
            if now-last_status > 1:
                write_json(args.status_dir / "status.json", {"pid": os.getpid(), "state": "viewer_open", "updated": time.time(),
                           "checkpoint": str(args.checkpoint.resolve()), "stage": player.stage.name,
                           "episode": player.episode, "steps": sim.steps, "result": player.reason})
                last_status = now
            deadline += C.CTRL_DT / control["speed"]
            if deadline < time.monotonic() - .1:
                deadline = time.monotonic()
            time.sleep(max(0, deadline-time.monotonic()))
    write_json(args.status_dir / "status.json", {"pid": os.getpid(), "state": "closed", "updated": time.time()})


if __name__ == "__main__":
    main()

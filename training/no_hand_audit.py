"""Stage 0 of no-hand-24m: matched full-scene baseline measurements, no learning."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from env import sim as reference
from training.export_onnx import CompetitionPolicy
from training.queue_training import ROOT, detached, write_json

CANDIDATES = {
    "navigation": "out/obstacle_navigation/last.pt",
    "foot_nudge": "out/pushing_arm_support_v3/evaluated_100.pt",
    "step_8cm": "out/pushing_arm_support_v3/evaluated_700.pt",
}
STAGES = ["audit_base", "walk_turn_recover", "run_clear_ground", "step_descend",
          "hop_land", "clear_low_obstacles", "local_routes", "uncertain_footing",
          "connect_segments", "robust_24m", "improve_speed"]


class ContactMeter:
    """Read solved contacts at every physics step, including floor and walls.

    Strict clean success rejects every force-bearing external arm contact above
    1e-6 N. The separate support diagnostic (1 N / .1 Ns) is provisional pending
    calibration; it is never used to admit an episode to the clean-success set.
    """
    def __init__(self, model):
        self.robot = set()
        self.arms = set()
        pelvis = model.body("pelvis").id
        roots = {model.body(n).id for n in ("left_elbow_link", "right_elbow_link")}
        for body in range(model.nbody):
            ancestors, parent = {body}, body
            while parent:
                parent = int(model.body_parentid[parent])
                ancestors.add(parent)
            if pelvis in ancestors:
                self.robot.add(body)
            if roots & ancestors:
                self.arms.add(body)
        self.peak = self.impulse = self.duration = 0.0
        self.contact_samples = 0

    def observe(self, model, data):
        force = 0.0
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if ((a in self.arms and b not in self.robot) or
                    (b in self.arms and a not in self.robot)):
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, wrench)
                force += float(np.linalg.norm(wrench[:3]))
        self.record(force, model.opt.timestep)

    def record(self, force, dt):
        self.peak = max(self.peak, force)
        self.impulse += force * dt
        if force > 1e-6:
            self.contact_samples += 1
        if force > 1:
            self.duration += dt

    @property
    def support(self):
        return self.duration >= .1 or self.impulse >= .1


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    weights = saved["model_state_dict"]
    policy = CompetitionPolicy()
    policy.rnn.load_state_dict({k.removeprefix("memory_a.rnn."): v for k, v in weights.items()
                               if k.startswith("memory_a.rnn.")})
    policy.actor.load_state_dict({k.removeprefix("actor."): v for k, v in weights.items()
                                 if k.startswith("actor.")})
    assert policy.load_normalizer(weights)
    policy.eval()
    return policy


@torch.inference_mode()
def episode(policy, seed, instance, cap, heartbeat=lambda _: None):
    sim = reference.ParkourSim(reference.instance_spec(instance, 2, seed))
    obs = sim.reset()
    meter = ContactMeter(sim.model)
    memory = torch.zeros(1, reference.STATE_DIM)
    crossing = stabilized = None
    hold = 0
    reach = {str(x): None for x in (8, 12, 16, 20, 24)}
    trajectory = []
    original_step = mujoco.mj_step

    def measured_step(model, data):
        original_step(model, data)
        meter.observe(model, data)

    # Wrap the installed CPU step only inside this single-threaded evaluator.
    # All control, geometry, observations and terminal logic stay in env.sim.
    with patch.object(reference.mujoco, "mj_step", measured_step):
        for step in range(round(cap / .02)):
            action, memory = policy(torch.from_numpy(obs[None]), memory)
            result = sim.step(action.numpy()[0], max_steps=round(cap / .02))
            obs = result.obs
            elapsed = sim.steps * .02
            x = float(sim.data.qpos[0])
            for mark in reach:
                if x >= int(mark) and reach[mark] is None:
                    reach[mark] = elapsed
            if x >= 24 and crossing is None:
                crossing = elapsed
            failure = result.terminal_reason in ("fell", "out_of_bounds", "physics_glitch", "invalid")
            upright = sim.data.xmat[sim._pelvis].reshape(3, 3)[2, 2] >= .85
            hold = hold + 1 if crossing is not None and upright and not failure else 0
            # The crossing step itself is not part of the subsequent .5 s hold.
            if hold >= 26:
                stabilized = elapsed
            if step % 50 == 0:
                trajectory.append([elapsed, *map(float, sim.data.qpos[:3])])
                heartbeat({"episode_seconds": elapsed, "current_x": x})
            if stabilized is not None or result.terminal_reason:
                break
    return {"layout_seed": seed, "instance": instance, "success": stabilized is not None and meter.contact_samples == 0,
            "crossing_seconds": crossing, "stabilized_seconds": stabilized,
            "reach_times": reach, "furthest_x": sim.max_x, "distance": sim.max_x-reference.START_X,
            "terminal_reason": result.terminal_reason or "prefix_stabilized",
            "any_hand_contact": meter.contact_samples > 0, "meaningful_support_provisional": meter.support,
            "hand_peak_force_n": meter.peak, "hand_impulse_ns": meter.impulse,
            "hand_support_seconds": meter.duration, "official_progress_at_prefix_stop": sim.progress,
            "official_score": None, "trajectory_1hz": trajectory,
            "replay": "Use checkpoint, layout_seed and instance with env.sim.instance_spec; memory starts at zero."}


def summarize(rows):
    times = [r["stabilized_seconds"] for r in rows if r["success"]]
    n = len(rows)
    return {"episodes": n, "success": sum(r["success"] for r in rows)/n,
            "failure": sum(r["terminal_reason"] in ("fell", "out_of_bounds") for r in rows)/n,
            "glitch": sum(r["terminal_reason"] == "physics_glitch" for r in rows)/n,
            "distance": float(np.mean([r["distance"] for r in rows])),
            "lower_tail_x": float(np.percentile([r["furthest_x"] for r in rows], 10)),
            "any_hand_contact_rate": sum(r["any_hand_contact"] for r in rows)/n,
            "support_rate_provisional": sum(r["meaningful_support_provisional"] for r in rows)/n,
            "median_arrival_seconds": float(np.median(times)) if times else None,
            "p90_arrival_seconds": float(np.percentile(times, 90)) if times else None,
            "reach_rates": {str(x): sum(r["reach_times"][str(x)] is not None for r in rows)/n for x in (8,12,16,20,24)},
            "terminal_reasons": dict(Counter(r["terminal_reason"] for r in rows)),
            "official_score": None}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT/"out/no_hand_24m")
    parser.add_argument("--layouts", type=int, default=20)
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=40)
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    if not directory.is_relative_to(ROOT/"out") or min(args.layouts, args.instances, args.seconds) <= 0:
        parser.error("Use positive budgets and a directory inside out/")
    if (directory/"status.json").exists() or (args.background and (directory/"launch.json").exists()):
        parser.error("Audit already exists; choose a fresh run directory")
    if args.background:
        import sys
        pid = detached([sys.executable, "-u", "-m", "training.no_hand_audit", "--run-dir", str(directory),
                        "--layouts", str(args.layouts), "--instances", str(args.instances), "--seconds", str(args.seconds)], directory)
        print(f"Started no-hand stage 0, PID {pid}")
        return
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=True)
    total = len(CANDIDATES)*args.layouts*args.instances
    state = {"pid": os.getpid(), "state": "auditing", "stage": "audit_base", "stage_index": 0,
             "completed_updates": 0, "completed_episodes": 0, "total_episodes": total,
             "note": "Stage 0 baseline audit; optimizer training has not started. Strict no-contact success; support thresholds provisional."}
    config = {"args": {"layouts": args.layouts, "instances": args.instances, "episode_seconds": args.seconds},
              "curriculum": [{"name": stage} for stage in STAGES], "mujoco": mujoco.__version__,
              "candidates": {name: {"path": path, "sha256": hashlib.sha256((ROOT/path).read_bytes()).hexdigest()}
                             for name, path in CANDIDATES.items()},
              "layout_seeds": list(range(924000, 924000+args.layouts)),
              "final_test_reserved_seeds": list(range(925000, 925050)),
              "contact_thresholds": {"strict_contact_n": 1e-6, "provisional_force_n": 1, "provisional_duration_s": .1, "provisional_impulse_ns": .1}}
    write_json(directory/f"config_{time.strftime('%Y%m%d_%H%M%S')}.json", config)
    results = {name: [] for name in CANDIDATES}
    last_write = 0

    def heartbeat(details):
        nonlocal last_write
        state.update(details, updated_at=time.time())
        if time.monotonic()-last_write >= 5:
            write_json(directory/"status.json", state)
            last_write = time.monotonic()
        if (directory/"STOP").exists():
            raise InterruptedError("STOP requested")

    try:
        policies = {name: load_policy(ROOT/path) for name, path in CANDIDATES.items()}
        for seed in config["layout_seeds"]:
            for instance in range(args.instances):
                for name, policy in policies.items():
                    state.update(candidate=name, layout_seed=seed, instance=instance)
                    write_json(directory/"status.json", state)
                    begin = time.monotonic()
                    row = episode(policy, seed, instance, args.seconds, heartbeat)
                    row.update(candidate=name, checkpoint=CANDIDATES[name], wall_seconds=time.monotonic()-begin)
                    results[name].append(row)
                    with (directory/"episodes.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(row)+"\n")
                    summary = dict(summarize(results[name]), candidate=name, stage=name,
                                   completed_updates=0, completed_episodes=state["completed_episodes"]+1)
                    with (directory/"evaluations.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(summary)+"\n")
                    state.update(completed_episodes=state["completed_episodes"]+1, last_evaluation=summary,
                                 candidate_summaries={n: summarize(r) for n, r in results.items() if r})
                    write_json(directory/"status.json", state)
                    print(json.dumps(summary), flush=True)
        summaries = {name: summarize(rows) for name, rows in results.items()}
        write_json(directory/"audit_report.json", {"candidates": summaries, "status": "baseline_measurements_complete",
                   "next": "Calibrate contact diagnostics, audit retained skills, then choose starting weights and pilot budgets. No automatic promotion."})
        state.update(state="audit_complete", note="Baseline measurements complete; remaining Stage 0 calibration and pilots precede optimizer training.")
    except InterruptedError:
        state.update(state="stopped")
    except Exception as error:
        state.update(state="failed", error=repr(error))
        raise
    finally:
        write_json(directory/"status.json", state)


if __name__ == "__main__":
    main()

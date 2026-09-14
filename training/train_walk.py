"""Train a bounded, resumable walking curriculum on the local CUDA GPU.

Run from repository root: python -m training.train_walk --run-dir out/walking_balance
Create RUN_DIR/STOP to request a checkpoint and clean stop after the current update.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
wp.config.kernel_cache_dir = str(ROOT / "out" / "warp_cache")

from rsl_rl.runners import OnPolicyRunner
from training.curriculum import STAGES, as_config, promote
from training.ppo_config import train_cfg
from training.scramble.walking_env import WalkingEnv


def replace_with_retry(source, target):
    """Windows readers can briefly deny replacement even for an atomic rename."""
    for attempt in range(6):
        try:
            os.replace(source, target)
            return True
        except PermissionError:
            if attempt == 5:
                return False
            time.sleep(0.02 * 2 ** attempt)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    if not replace_with_retry(tmp, path):
        # Status is telemetry: a dashboard reader must never abort GPU training.
        print(f"Status file busy; skipping this update: {path}", flush=True)
        return False
    return True


class StopTraining(Exception):
    pass


class WalkingRunner(OnPolicyRunner):
    def __init__(self, *args, run_dir, deadline, **kwargs):
        self.run_dir = run_dir
        self.deadline = deadline
        self.passes = 0
        self.last_evaluation = None
        super().__init__(*args, **kwargs)

    def save(self, path, infos=None):
        infos = {"stage": self.env.stage_index, "passes": self.passes,
                 "last_evaluation": self.last_evaluation, "timesteps": self.tot_timesteps,
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                 "curriculum": as_config()}
        tmp = str(path) + ".tmp"
        super().save(tmp, infos)
        if not replace_with_retry(tmp, path):
            # The complete temporary checkpoint remains recoverable.
            print(f"Checkpoint target busy; saved checkpoint remains at {tmp}", flush=True)

    def log(self, locs, *args, **kwargs):
        if locs["it"] % 10 == 0:
            super().log(locs, *args, **kwargs)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                super().log(locs, *args, **kwargs)
        write_json(self.run_dir / "status.json", {
            "state": "training", "pid": os.getpid(), "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": self.env.stage.name, "stage_index": self.env.stage_index,
            "completed_updates": locs["it"] + 1, "transitions": self.tot_timesteps,
            "last_update_seconds": locs["collection_time"] + locs["learn_time"],
            "last_evaluation": self.last_evaluation,
        })
        if time.monotonic() >= self.deadline or (self.run_dir / "STOP").exists():
            raise StopTraining("Runtime limit or STOP file reached")


@torch.no_grad()
def evaluate(policy, env, stage, seed=100013):
    """Count exactly one complete, deterministic-action episode per held-out world."""
    memories = (policy.memory_a.hidden_state, policy.memory_c.hidden_state)
    was_training = policy.training
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed + stage)
            env.set_stage(stage)
            policy.eval()
            policy.reset()
            obs = env.get_observations()
            seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            rows = {key: [] for key in ("success", "failure", "glitch", "distance", "speed_rmse",
                                       "mean_yaw", "mean_tilt", "episode_steps", "push_count")}
            for _ in range(env.max_episode_length):
                actions = policy.act_inference(obs)
                obs, _, done, extras = env.step(actions)
                first = done & ~seen
                if first.any():
                    for key in rows:
                        rows[key].append(extras[key][first].float().cpu())
                seen |= done
                policy.reset(done)
                if bool(seen.all()):
                    break
            assert bool(seen.all()), "Validation must count completed episodes, not live steps"
            result = {key: float(torch.cat(values).mean()) for key, values in rows.items()}
            result.update(stage=STAGES[stage].name, stage_index=stage,
                          episodes=env.num_envs, seed=seed + stage)
            result["distance_p10"] = float(torch.quantile(torch.cat(rows["distance"]), 0.1))
            return result
    finally:
        policy.memory_a.hidden_state, policy.memory_c.hidden_state = memories
        policy.train(was_training)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "out" / "walking_balance")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Two updates plus validation and ONNX export")
    args = parser.parse_args()
    if min(args.envs, args.eval_envs, args.iterations, args.eval_every, args.max_hours) <= 0:
        parser.error("Environment counts, iteration limits, and runtime must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use the installed D:\\isaac_env Python")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "status.json").exists() and not args.resume:
        raise RuntimeError(f"Run already exists: {run_dir}. Use --resume or a new --run-dir.")
    if (run_dir / "STOP").exists():
        raise RuntimeError("Remove the run's STOP file before starting/resuming")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.40)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.smoke:
        args.envs, args.eval_envs, args.iterations, args.eval_every = 64, 16, 2, 2
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "tensordict")}
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "curriculum": as_config(), "ppo": train_cfg(), "packages": versions,
              "gpu": torch.cuda.get_device_name(), "backend": "MuJoCo Warp (native PyTorch API)"}
    write_json(run_dir / f"config_{time.strftime('%Y%m%d_%H%M%S')}.json", config)
    write_json(run_dir / "status.json", {"state": "initializing", "pid": os.getpid(), "stage": STAGES[0].name})
    print(json.dumps(config, indent=2), flush=True)
    deadline = time.monotonic() + args.max_hours * 3600
    env = WalkingEnv(args.envs, seed=args.seed)
    validation_env = WalkingEnv(args.eval_envs, seed=100013)
    runner = WalkingRunner(env, train_cfg(), str(run_dir), device="cuda",
                           run_dir=run_dir, deadline=deadline)
    if args.resume:
        infos = runner.load(str(args.resume), map_location="cuda")
        if infos.get("curriculum") != as_config():
            raise RuntimeError("Checkpoint curriculum differs; use its matching source/config")
        env.set_stage(infos["stage"])
        runner.passes = infos["passes"]
        runner.last_evaluation = infos["last_evaluation"]
        runner.tot_timesteps = infos["timesteps"]
        runner.current_learning_iteration += 1
        torch.set_rng_state(infos["torch_rng"].cpu())
        torch.cuda.set_rng_state(infos["cuda_rng"].cpu())
    state = "iteration_limit"
    from training.export_onnx import export
    try:
        while runner.current_learning_iteration < args.iterations:
            count = min(args.eval_every, args.iterations - runner.current_learning_iteration)
            runner.learn(count, init_at_random_ep_len=False)
            evaluation = evaluate(runner.alg.policy, validation_env, env.stage_index)
            evaluation["completed_updates"] = runner.current_learning_iteration + 1
            runner.last_evaluation = evaluation
            with (run_dir / "evaluations.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(evaluation) + "\n")
            print("VALIDATION " + json.dumps(evaluation), flush=True)
            old_stage = env.stage_index
            new_stage, runner.passes = promote(old_stage, runner.passes, evaluation["success"])
            checkpoint = run_dir / f"evaluated_{runner.current_learning_iteration + 1}.pt"
            runner.save(str(checkpoint))
            export(str(checkpoint), str(run_dir / "latest.onnx"))
            if new_stage != old_stage:
                print(f"PROMOTION {env.stage.name} -> {STAGES[new_stage].name}", flush=True)
                env.set_stage(new_stage)
                runner.alg.policy.reset()
            elif old_stage == len(STAGES) - 1 and runner.passes >= 2:
                state = "curriculum_passed"
                break
            runner.save(str(run_dir / "last.pt"))
            runner.current_learning_iteration += 1
    except StopTraining as exc:
        state = "stopped"
        print(str(exc), flush=True)
    except BaseException:
        # Preserve recoverable progress for I/O/runtime failures, without presenting
        # non-finite weights as a usable checkpoint.
        try:
            if all(torch.isfinite(p).all() for p in runner.alg.policy.parameters()):
                runner.save(str(run_dir / "recovery.pt"))
        except Exception as recovery_error:
            print(f"Recovery checkpoint failed: {recovery_error}", flush=True)
        write_json(run_dir / "status.json", {"state": "failed", "pid": os.getpid(),
                   "stage": env.stage.name, "last_iteration": runner.current_learning_iteration})
        raise
    else:
        pass
    final_path = run_dir / "last.pt"
    # current_learning_iteration refers to the next update after a normally finished chunk.
    if state == "iteration_limit":
        runner.current_learning_iteration -= 1
    runner.save(str(final_path))
    export(str(final_path), str(run_dir / "latest.onnx"))
    write_json(run_dir / "status.json", {"state": state, "pid": os.getpid(),
               "stage": env.stage.name, "completed_updates": runner.current_learning_iteration + 1,
               "transitions": runner.tot_timesteps, "last_evaluation": runner.last_evaluation})
    print(f"Training ended: {state}; checkpoint: {final_path}", flush=True)


if __name__ == "__main__":
    main()

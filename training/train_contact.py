"""Train obstacle navigation or pushing after a prerequisite checkpoint is ready."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import time

import torch

from training.train_walk import ROOT, StopTraining, WalkingRunner, replace_with_retry, write_json
from training.contact_curriculum import CURRICULA, PUSHING_V2, ContactStage, settings, reward_settings
from training.ppo_config import train_cfg
from training.scramble.contact_env import ContactEnv
from training.export_onnx import export


class ContactRunner(WalkingRunner):
    def save(self, path, infos=None):
        # Use the parent library save, with this curriculum's own metadata.
        from rsl_rl.runners import OnPolicyRunner
        infos = {"family": self.env.family, "stage": self.env.stage_index, "passes": self.passes,
                 "last_evaluation": self.last_evaluation, "timesteps": self.tot_timesteps,
                 "curriculum": settings(self.env.family), "reward": reward_settings(self.env.family), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state()}
        tmp = str(path) + ".tmp"
        OnPolicyRunner.save(self, tmp, infos)
        if not replace_with_retry(tmp, path):
            raise PermissionError(f"Checkpoint could not be published; complete data is in {tmp}")


@torch.no_grad()
def evaluate(policy, env, seed=200023, empty=False):
    memories = (policy.memory_a.hidden_state, policy.memory_c.hidden_state)
    was_training = policy.training
    try:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed + env.stage_index)
            env.force_empty = empty
            obs = env.reset_all()
            policy.eval()
            policy.reset()
            seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            rows = {key: [] for key in ("success", "failure", "glitch", "distance", "arm_contact_steps",
                                       "box_displacement", "episode_steps", "contact_rate", "push_rate", "wrist_distance",
                                       "foot_contact_steps", "foot_contact_rate", "support_steps", "support_rate", "heavy_box")}
            for _ in range(env.max_episode_length):
                obs, _, done, extras = env.step(policy.act_inference(obs))
                first = done & ~seen
                if first.any():
                    for key in rows:
                        rows[key].append(extras[key][first].float().cpu())
                seen |= done
                policy.reset(done)
                if bool(seen.all()):
                    break
            assert bool(seen.all()), "Incomplete evaluation episodes"
            result = {key: float(torch.cat(values).mean()) for key, values in rows.items()}
            if env.stage.mode == "choice" and not empty:
                heavy = torch.cat(rows["heavy_box"]).bool()
                successes = torch.cat(rows["success"])
                for label, mask in (("light", ~heavy), ("heavy", heavy)):
                    result[label + "_episodes"] = int(mask.sum())
                    result[label + "_success"] = float(successes[mask].mean()) if mask.any() else None
            result.update(stage=env.stage.name, stage_index=env.stage_index, family=env.family,
                          episodes=env.num_envs, seed=seed + env.stage_index, empty_room=empty)
            return result
    finally:
        env.force_empty = False
        policy.memory_a.hidden_state, policy.memory_c.hidden_state = memories
        policy.train(was_training)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--family", choices=list(CURRICULA), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--warm-start", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--eval-envs", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-hours", type=float, default=6)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.envs, args.eval_envs, args.iterations, args.eval_every = 16, 8, 2, 2
    if min(args.envs, args.eval_envs, args.iterations, args.eval_every, args.max_hours) <= 0:
        parser.error("Counts and limits must be positive")
    run_dir = args.run_dir.resolve()
    if (run_dir / "status.json").exists() and not args.resume:
        parser.error("Existing run requires --resume")
    if (run_dir / "STOP").exists():
        parser.error("Remove the run's STOP file before resuming")
    checkpoint_path = (args.warm_start or args.resume).resolve()
    if not checkpoint_path.is_file():
        parser.error(f"Missing prerequisite checkpoint: {checkpoint_path}")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    stage = checkpoint["infos"]["stage"] if args.resume else 0
    if args.resume and (checkpoint["infos"].get("family") != args.family
                        or [asdict(ContactStage(**s)) for s in checkpoint["infos"]["curriculum"]] != settings(args.family)
                        or checkpoint["infos"].get("reward", {"version": 1}) != reward_settings(args.family)):
        parser.error("Checkpoint belongs to a different curriculum")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.35)
    torch.manual_seed(args.seed)
    cfg = train_cfg()
    cfg["algorithm"]["learning_rate"] = 1e-4
    cfg["algorithm"]["entropy_coef"] = 0.003
    write_json(run_dir / "status.json", {"state": "initializing", "pid": os.getpid(), "family": args.family})
    write_json(run_dir / f"config_{time.strftime('%Y%m%d_%H%M%S')}.json", {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "curriculum": settings(args.family), "prerequisite": str(checkpoint_path),
        "backend": "MuJoCo Warp", "ppo": cfg, "reward": reward_settings(args.family)})
    deadline = time.monotonic() + args.max_hours * 3600
    print(f"Creating {args.family} stage {stage} with {args.envs} worlds", flush=True)
    env = ContactEnv(args.family, stage, args.envs, args.seed)
    validation = ContactEnv(args.family, stage, args.eval_envs, 200023, evaluation=True)
    hand_anchor = (ContactEnv(args.family, 1, args.eval_envs, 400023, evaluation=True,
                              stage_config=PUSHING_V2[1]) if args.family == "pushing_arm_support" else None)
    runner = ContactRunner(env, cfg, str(run_dir), device="cuda", run_dir=run_dir, deadline=deadline)
    if args.resume:
        info = runner.load(str(checkpoint_path), map_location="cuda")
        runner.passes, runner.last_evaluation = info["passes"], info["last_evaluation"]
        runner.tot_timesteps = info["timesteps"]
        runner.current_learning_iteration += 1
        torch.set_rng_state(info["torch_rng"].cpu())
        torch.cuda.set_rng_state(info["cuda_rng"].cpu())
    else:
        # Transfer the actor, its normalization and recurrent memory weights. New value
        # targets and optimizer prevent the old standing/walking reward scale carrying over.
        actor = {k: v for k, v in checkpoint["model_state_dict"].items()
                 if k.startswith(("actor.", "memory_a.", "actor_obs_normalizer.")) or k == "log_std"}
        assert actor and all(torch.isfinite(v).all() for v in actor.values())
        runner.alg.policy.load_state_dict(actor, strict=False)
        print(f"Warm-started {len(actor)} actor tensors from {checkpoint_path}", flush=True)
    del checkpoint
    state = "iteration_limit"
    try:
        while runner.current_learning_iteration < args.iterations:
            runner.learn(min(args.eval_every, args.iterations - runner.current_learning_iteration))
            measured = evaluate(runner.alg.policy, validation)
            retained = evaluate(runner.alg.policy, validation, seed=300023, empty=True)
            measured["walking_retention"] = retained["success"]
            measured["completed_updates"] = runner.current_learning_iteration + 1
            runner.last_evaluation = measured
            passed = (measured["success"] >= env.stage.pass_rate and retained["success"] >= 0.90
                      and measured["glitch"] == 0 and retained["glitch"] == 0)
            if env.stage.mode == "choice":
                passed = passed and all(measured.get(k + "_success") is not None and
                                        measured[k + "_success"] >= env.stage.pass_rate for k in ("light", "heavy"))
            if hand_anchor is not None and (passed or measured["completed_updates"] % 250 == 0 or args.smoke):
                anchor_result = evaluate(runner.alg.policy, hand_anchor, seed=400023)
                measured["hand_retention"] = anchor_result["success"]
                measured["hand_retention_glitch"] = anchor_result["glitch"]
            runner.passes = runner.passes + 1 if passed else 0
            with (run_dir / "evaluations.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(measured) + "\n")
            print("VALIDATION " + json.dumps(measured), flush=True)
            path = run_dir / f"evaluated_{runner.current_learning_iteration + 1}.pt"
            runner.save(str(path))
            export(str(path), str(run_dir / "latest.onnx"))
            if runner.passes >= 2:
                if env.stage_index == len(CURRICULA[args.family]) - 1:
                    state = "curriculum_passed"
                    break
                stage = env.stage_index + 1
                print(f"PROMOTION -> {CURRICULA[args.family][stage].name}", flush=True)
                runner.passes = 0
                runner.env = None
                del env, validation
                gc.collect()
                torch.cuda.empty_cache()
                env = ContactEnv(args.family, stage, args.envs, args.seed + stage)
                validation = ContactEnv(args.family, stage, args.eval_envs, 200023, evaluation=True)
                runner.env = env
                runner.alg.policy.reset()
            runner.save(str(run_dir / "last.pt"))
            runner.current_learning_iteration += 1
    except StopTraining:
        state = "stopped"
    except BaseException:
        try:
            if all(torch.isfinite(p).all() for p in runner.alg.policy.parameters()):
                runner.save(str(run_dir / "recovery.pt"))
        except Exception as error:
            print(f"Recovery save failed: {error}", flush=True)
        write_json(run_dir / "status.json", {"state": "failed", "pid": os.getpid(), "family": args.family})
        raise
    if state == "iteration_limit":
        runner.current_learning_iteration -= 1
    runner.save(str(run_dir / "last.pt"))
    export(str(run_dir / "last.pt"), str(run_dir / "latest.onnx"))
    write_json(run_dir / "status.json", {"state": state, "pid": os.getpid(), "family": args.family,
               "stage": env.stage.name, "stage_index": env.stage_index,
               "completed_updates": runner.current_learning_iteration + 1,
               "transitions": runner.tot_timesteps, "last_evaluation": runner.last_evaluation})
    print(f"Training ended: {state}", flush=True)


if __name__ == "__main__":
    main()

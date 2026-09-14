"""Contract, GPU reset, terminal, curriculum, and short physics checks."""
from pathlib import Path
from unittest.mock import patch

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

wp.config.kernel_cache_dir = str(Path(__file__).resolve().parents[1] / "out" / "warp_cache")

from training.curriculum import STAGES, promote
from training.scramble import contract as C
from training.scramble.walking_env import WalkingEnv


def main():
    env = WalkingEnv(16, seed=17)
    assert promote(0, 0, 0.95) == (0, 1)
    assert promote(0, 1, 0.95) == (1, 0)
    assert promote(0, 1, 0.50) == (0, 0)
    assert promote(3, 1, 1.0) == (3, 2)
    S = C.ref_sim
    # Construct the CPU reference with the exact same empty-room scene, with no global mutation.
    params = S.instance_spec(0, 12, 7)
    with patch.object(S, "_round_scene", return_value=(env.mjm, [], [])):
        cpu = S.ParkourSim(params)
    cpu.reset()
    worst = 0
    for x, y, yaw in [(-0.8, 0, 0), (3, 0.4, 0.3), (15, -0.5, -0.2), (44.8, 0, 0)]:
        cpu.data.qpos[:2] = [x, y]
        cpu.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(cpu.model, cpu.data)
        for name in ("qpos", "qvel", "xpos"):
            getattr(env, name)[0] = torch.as_tensor(getattr(cpu.data, name), dtype=torch.float32, device="cuda")
        env.xmat[0] = torch.as_tensor(cpu.data.xmat.reshape(-1, 3, 3), dtype=torch.float32, device="cuda")
        env.steps[0] = 0
        env.action[0] = 0
        diff = float(np.max(np.abs(cpu._obs() - env._obs()[0].cpu().numpy())))
        worst = max(worst, diff)
    assert worst < 1e-4, f"Observation mismatch: {worst}"
    print(f"PASS CPU/GPU observations: max difference {worst:.3g}", flush=True)

    # One control step from the same state and wind; no long-horizon equality assumption.
    env.reset_all()
    cpu.reset()
    env.qpos[:] = torch.as_tensor(cpu.data.qpos, dtype=torch.float32, device="cuda")
    env.qvel[:] = torch.as_tensor(cpu.data.qvel, dtype=torch.float32, device="cuda")
    env.wind[:] = torch.as_tensor(params.wind, dtype=torch.float32, device="cuda")
    mjw.forward(env.m, env.d)
    a = np.random.default_rng(7).uniform(-0.1, 0.1, C.ACT_DIM)
    cpu.step(a)
    env.target[:] = torch.as_tensor(a, dtype=torch.float32, device="cuda") * C.ACTION_SCALE + env.default_angles
    env._run_substeps()
    drift = float(np.max(np.abs(cpu.data.qpos - env.qpos[0].cpu().numpy())))
    assert drift < 0.005, f"Short physics divergence: {drift}"
    print(f"PASS one control-step physics: max qpos difference {drift:.3g}", flush=True)

    env.reset_all()
    # NaN actions must terminate cleanly and emit fully fresh finite reset observations.
    actions = torch.zeros(16, 22, device="cuda")
    actions[0, 0] = float("nan")
    obs, reward, done, extras = env.step(actions)
    assert done[0] and extras["glitch"][0] and not extras["success"][0]
    assert env.steps[0] == 0 and torch.isfinite(reward).all()
    assert all(torch.isfinite(value).all() for value in obs.values())
    assert torch.allclose(obs["policy"][0, 79], env.qpos[0, 1])
    assert torch.allclose(obs["policy"][0, 0:3], -env.xmat[0, env.pelvis, 2, :])
    assert torch.count_nonzero(env.action[0]) == 0
    print("PASS invalid actions, reset kinematics, finite rewards and observations", flush=True)

    env.reset_all()
    env.steps[:] = env.max_episode_length - 1
    _, _, done, extras = env.step(torch.zeros(16, 22, device="cuda"))
    assert done.all() and not extras["time_outs"].any()
    env.set_stage(3)
    env.steps[:] = 150
    _, _, _, extras = env.step(torch.zeros(16, 22, device="cuda"))
    assert (extras["push_count"] == 1).all()
    assert env.max_episode_length == round(STAGES[3].seconds / C.CTRL_DT)
    print("PASS finite horizons, push schedule, stage changes, promotion gates", flush=True)
    # PPO collects in inference_mode, but promotion/reset happens outside it.
    # Persistent buffers must not be replaced by newly allocated inference tensors.
    env.set_stage(0)
    for stage in range(1, len(STAGES)):
        with torch.inference_mode():
            env.step(torch.zeros(16, 22, device="cuda"))
        for name in ("max_x", "max_drift", "max_lateral", "prev_vel"):
            assert not torch.is_inference(getattr(env, name)), name
        env.set_stage(stage)
        assert (env.steps == 0).all()
        assert torch.isfinite(env.get_observations()["policy"]).all()
    print("PASS all curriculum transitions after inference-mode rollouts", flush=True)


if __name__ == "__main__":
    main()

"""Check moving-box perception, real support sensors, and all scene levels."""
import argparse
from unittest.mock import patch

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from training.train_walk import ROOT
from training.contact_curriculum import CURRICULA, PUSHING_V2, scene
from training.scramble import contract as C
from training.scramble.contact_env import ContactEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-levels", action="store_true")
    args = parser.parse_args()
    with patch.dict(CURRICULA, pushing_arm_support=PUSHING_V2):
        env = ContactEnv("pushing_arm_support", num_envs=4, evaluation=True)
    S = C.ref_sim
    with patch.object(S, "_round_scene", return_value=(env.mjm, [], [])):
        cpu = S.ParkourSim(S.instance_spec(0, 12, 7))
    cpu.reset()
    worst = 0
    adr = env.box_qadr[0]
    # Avoid exact ray/box edge coincidence: CPU float64 and GPU float32 can
    # legitimately choose different sides of a discontinuity at that boundary.
    for angle, box_x, robot_z in [(0, 1.217, 1.593), (0.3, 0.7, 1.4), (-0.4, 1.1, 1.593)]:
        cpu.reset()
        cpu.data.qpos[0] = 0
        cpu.data.qpos[2] = robot_z
        cpu.data.qpos[3:7] = [1, 0, 0, 0]
        cpu.data.qpos[adr:adr + 2] = [box_x, 0.1]
        axis = np.array([0.3, 0.5, 1.0])
        axis /= np.linalg.norm(axis)
        cpu.data.qpos[adr + 3:adr + 7] = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        mujoco.mj_forward(cpu.model, cpu.data)
        for name in ("qpos", "qvel", "xpos"):
            getattr(env, name)[0] = torch.as_tensor(getattr(cpu.data, name), device="cuda", dtype=torch.float32)
        for name in ("xmat", "geom_xmat"):
            wp.to_torch(getattr(env.d, name))[0] = torch.as_tensor(getattr(cpu.data, name).reshape(-1, 3, 3),
                                                                 device="cuda", dtype=torch.float32)
        wp.to_torch(env.d.geom_xpos)[0] = torch.as_tensor(cpu.data.geom_xpos, device="cuda", dtype=torch.float32)
        env.steps[0] = 0
        env.action[0] = 0
        diff = np.abs(cpu._obs() - env._obs()[0].cpu().numpy())
        if diff.max() >= 1e-4:
            print("Ray mismatch fixture", angle, box_x, robot_z,
                  [(int(i), float(cpu._obs()[i]), float(env._obs()[0, i]))
                   for i in np.flatnonzero(diff >= 1e-4)], flush=True)
        worst = max(worst, float(diff.max()))
    assert worst < 1e-4, f"Moving-box observation mismatch: {worst}"
    print(f"PASS translated/rotated-box CPU/GPU observations: max difference {worst:.3g}", flush=True)

    # Deliberately put a box in contact with the wrist to exercise the actual
    # MuJoCo force sensor (a collision fixture, not a valid episode reset).
    cpu.reset()
    wrist = cpu.data.xpos[cpu.model.body("left_wrist_roll_link").id].copy()
    cpu.data.qpos[adr:adr + 3] = wrist + [0.25, 0, 0]
    mujoco.mj_forward(cpu.model, cpu.data)
    assert np.linalg.norm(cpu.data.sensordata[:3]) > 1, "CPU arm force sensor did not detect contact"
    env.qpos[:] = torch.as_tensor(cpu.data.qpos, device="cuda", dtype=torch.float32)
    env.qvel[:] = torch.as_tensor(cpu.data.qvel, device="cuda", dtype=torch.float32)
    mjw.forward(env.m, env.d)
    assert bool((env.sensor_forces.norm(dim=-1).amax(-1) > 1).all()), "GPU contact sensor did not detect contact"
    print("PASS wrist/box contact produces measured force on both CPU and GPU", flush=True)
    env.reset_all()
    assert bool((env.sensor_forces.norm(dim=-1).amax(-1) < 1e-5).all())
    actions = torch.zeros(4, 22, device="cuda")
    actions[0, 0] = float("nan")
    obs, rewards, done, extras = env.step(actions)
    assert done[0] and extras["glitch"][0] and not extras["success"][0]
    assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(rewards).all()
    assert (env.qpos[:, adr + 3:adr + 7].norm(dim=-1) - 1).abs().max() < 1e-5
    print("PASS box quaternions, sensor reset, and invalid-action recovery", flush=True)
    with torch.inference_mode():
        env.step(torch.zeros(4, 22, device="cuda"))
    for name in ("max_x", "max_displacement", "goal_hold", "last_proximity"):
        assert not torch.is_inference(getattr(env, name)), name
    env.reset_all()
    assert not env.arm_contact_steps.any()
    print("PASS contact reset after inference-mode rollout", flush=True)
    # Controlled transitions isolate the reward/gates; the physical force sensor
    # itself is exercised above. Walking past an untouched box must not pay.
    with patch.object(env, "_run_substeps", return_value=None):
        env.reset_all()
        env.qpos[:, 0] = env.stage.goal_x + 1
        mjw.forward(env.m, env.d)
        env.sensor_forces.zero_()
        _, bypass_reward, _, bypass = env.step(torch.zeros_like(env.action))
        assert not bypass["success"].any() and bool((bypass_reward < 0).all())
        env.reset_all()
        env.sensor_forces.zero_()
        _, waiting_reward, _, _ = env.step(torch.zeros_like(env.action))
        assert bool((waiting_reward <= 0).all()), "Near-box waiting must not earn survival reward"
        env.reset_all()
        for _ in range(env.stage.contact_steps):
            env.sensor_forces.fill_(2.0)
            _, contact_reward, _, _ = env.step(torch.zeros_like(env.action))
        assert bool((contact_reward > 5).all()), "Contact milestone should dominate walking past"
        env.sensor_forces.zero_()
        for _ in range(24):
            _, _, _, result = env.step(torch.zeros_like(env.action))
        assert bool(result["success"].all()), "First stage should pass after contact and upright hold"
        # Foot-only movement is never credited, even after a previous arm touch.
        env.reset_all()
        env.arm_contact_steps.fill_(3)
        env.qpos[:, adr] += 0.05
        env.sensor_forces.zero_()
        env.step(torch.zeros_like(env.action))
        assert not env.max_displacement.any()
        env.qpos[:, adr] += 0.02
        env.sensor_forces.fill_(2.0)
        env.step(torch.zeros_like(env.action))
        torch.testing.assert_close(env.max_displacement, torch.full_like(env.max_displacement, 0.02))
        env.qpos[:, adr] -= 0.01
        env.step(torch.zeros_like(env.action))
        env.qpos[:, adr] += 0.01
        env.step(torch.zeros_like(env.action))
        torch.testing.assert_close(env.max_displacement, torch.full_like(env.max_displacement, 0.02))
        env.reset_all()
    print("PASS revised reward: bypass/idle cannot pay, contact passes, only novel arm pushes count", flush=True)
    if args.all_levels:
        import gc
        del cpu, env
        gc.collect()
        for family, stages in CURRICULA.items():
            for stage in range(len(stages)):
                checked = ContactEnv(family, stage=stage, num_envs=4, evaluation=True)
                obs, rewards, dones, extras = checked.step(torch.zeros(4, 22, device="cuda"))
                assert all(torch.isfinite(v).all() for v in obs.values())
                assert not extras["glitch"].any()
                print(f"PASS GPU scene {family}/{stages[stage].name}", flush=True)
                del checked
                gc.collect()


if __name__ == "__main__":
    main()

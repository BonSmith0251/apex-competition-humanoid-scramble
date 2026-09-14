"""Physical foot sensors, support gates, and indistinguishable mixed-mass boxes."""
import gc
from unittest.mock import patch
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch

from training.train_walk import ROOT
from training.contact_curriculum import PUSHING
from training.scramble.contact_env import ContactEnv


def main():
    env = ContactEnv("pushing_arm_support", 0, 4, evaluation=True)
    adr = env.box_qadr[0]
    cpu = mujoco.MjData(env.mjm)
    cpu.qpos[:] = env.qpos[0].cpu().numpy()
    mujoco.mj_forward(env.mjm, cpu)
    # Deliberate collision fixture: physical foot sensor, not a valid episode spawn.
    cpu.qpos[adr:adr+3] = cpu.xpos[env.feet[0]] + [0.25, 0, 0]
    mujoco.mj_forward(env.mjm, cpu)
    assert np.linalg.norm(cpu.sensordata.reshape(-1, 3)[4]) > 1
    env.qpos[:] = torch.as_tensor(cpu.qpos, device="cuda", dtype=torch.float32)
    mjw.forward(env.m, env.d)
    assert bool((env._contact_forces()[:, 4].norm(dim=-1) > 1).all())
    print("PASS physical foot/box contact sensors on CPU and GPU", flush=True)
    with patch.object(env, "_run_substeps", return_value=None):
        env.reset_all()
        env.sensor_forces.zero_()
        env.sensor_forces[:, :4] = 4
        env.qpos[:, adr] += .04
        _, _, _, result = env.step(torch.zeros_like(env.action))
        assert not result["foot_contact_steps"].any() and not result["box_displacement"].any()
        env.reset_all()
        for _ in range(2):
            env.sensor_forces.zero_()
            env.sensor_forces[:, 4:] = 4
            env.qpos[:, adr] += .02
            _, reward, _, result = env.step(torch.zeros_like(env.action))
        assert bool((reward > 5).all()) and not result["arm_contact_steps"].any()
        env.sensor_forces.zero_()
        for _ in range(24):
            _, _, _, result = env.step(torch.zeros_like(env.action))
        assert bool(result["success"].all()), "Foot-only nudges must be able to complete"
    with torch.inference_mode():
        env.step(torch.zeros_like(env.action))
    env.reset_all()
    assert not torch.is_inference(env.foot_contact_steps) and not env.foot_contact_steps.any()
    print("PASS foot-only completion, hand exclusion, inference reset", flush=True)
    del env, cpu
    gc.collect()

    env = ContactEnv("pushing_arm_support", 2, 4, evaluation=True)
    with patch.object(env, "_run_substeps", return_value=None):
        env.reset_all()
        env.sensor_forces.zero_()
        env.sensor_forces[:, 4:] = 20
        center, _ = env._box_pose()
        env.xpos[:, env.feet] = center[:, None]  # side contact is not top support
        env.step(torch.zeros_like(env.action))
        assert not env.support_steps.any()
        env.xpos[:, env.feet, 2] = center[:, 2:3] + env.stage.height/2 + .03
        for _ in range(5):
            env.step(torch.zeros_like(env.action))
        assert bool((env.support_steps >= 5).all())
        env.qpos[:, 0] = env.stage.goal_x + .1
        env.sensor_forces.zero_()
        for _ in range(25):
            _, _, _, result = env.step(torch.zeros_like(env.action))
        assert bool(result["success"].all()) and not result["box_displacement"].any()
    print("PASS stepping requires top support and upright passage, not box movement", flush=True)
    del env
    gc.collect()

    env = ContactEnv("pushing_arm_support", len(PUSHING)-1, 4, evaluation=True)
    env.active_box[:] = torch.tensor([0, 1, 0, 1], device="cuda")
    env.qpos[1, :29] = env.qpos[0, :29]
    env.qvel[1, :28] = env.qvel[0, :28]
    for w in range(2):
        for b, adr in enumerate(env.box_qadr):
            env.qpos[w, adr:adr+7] = torch.tensor(
                [0 if b == w else 25+b, 0, .8+env.stage.height/2+.002, 1, 0, 0, 0], device="cuda")
    mjw.forward(env.m, env.d)
    torch.testing.assert_close(env._obs()[0], env._obs()[1], atol=1e-6, rtol=0)
    moves = []
    for w in range(2):
        cpu = mujoco.MjData(env.mjm)
        cpu.qpos[:] = env.qpos[w].cpu().numpy()
        bid, adr = env.box_bids[w], env.box_qadr[w]
        x = cpu.qpos[adr]
        cpu.xfrc_applied[bid, 0] = 40
        for _ in range(100):
            mujoco.mj_step(env.mjm, cpu)
        moves.append(float(cpu.qpos[adr]-x))
    assert moves[0] > .005 and moves[0] > 5 * abs(moves[1]), moves
    print(f"PASS same observations, different physical resistance: 40 N displacement {moves}", flush=True)
    with patch.object(env, "_run_substeps", return_value=None):
        env.reset_all()
        env.qpos[:, 0] = env.stage.goal_x + .1
        env.sensor_forces.zero_()
        for _ in range(25):
            _, _, _, result = env.step(torch.zeros_like(env.action))
        assert bool(result["success"].all()) and not result["foot_contact_steps"].any()
    print("PASS mixed traversal permits passage without compulsory probing/pushing", flush=True)


if __name__ == "__main__":
    main()

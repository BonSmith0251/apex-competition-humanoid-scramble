"""Physical detector calibration and no-hand reward/termination regression checks."""
from unittest.mock import patch
import json
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch

from training.train_walk import ROOT
from training.queue_training import write_json
from training.scramble import contract as C
from training.scramble.no_hand_env import NoHandEnv, practice_xml


def main():
    env = NoHandEnv(4,evaluation=True)
    model = env.mjm
    cpu = mujoco.MjData(model)
    cpu.qpos[:] = env.qpos[0].cpu().numpy()
    mujoco.mj_forward(model,cpu)
    noise = float(np.abs(cpu.sensordata[:-6]).max())
    assert noise < 1e-6,noise
    wrist = model.body('left_wrist_roll_link').id
    cpu.qpos[env.box_adr:env.box_adr+3] = cpu.xpos[wrist]+[.20,0,0]
    mujoco.mj_forward(model,cpu)
    cpu_force = float(np.linalg.norm(cpu.sensordata[:-6].reshape(-1,3),axis=-1).max())
    assert cpu_force>1,cpu_force
    env.qpos[:] = torch.as_tensor(cpu.qpos,dtype=torch.float32,device='cuda')
    env.qvel.zero_()
    mjw.forward(env.m,env.d)
    gpu_force = float(env.forces[:,:-2].norm(dim=-1).max())
    assert gpu_force>1,gpu_force
    env.peak.zero_()
    env.after_physics_step()
    assert bool((env.peak>1).all()),'GPU substep accumulator missed external contact'
    # Whole robot hand/forearm selectors must cover all external geoms, including unnamed ground.
    expected = 4*sum(model.geom_group==C.WORLD_GROUP)
    assert env.hand_sensor_count==expected,(env.hand_sensor_count,expected)
    print('PASS external contact on CPU/GPU and full environmental coverage',flush=True)
    with patch.object(env,'_run_substeps',return_value=None):
        env.eval_task='walking'
        env.reset_all()
        env.qpos[:,0] = 8.1
        for _ in range(25):
            _,_,_,extra = env.step(torch.zeros_like(env.action))
        assert not extra['success'].any(),'Hold interval was too short'
        _,_,_,extra = env.step(torch.zeros_like(env.action))
        assert extra['success'].all()
        env.reset_all()
        env.qpos[:,0] += .02
        _,_,_,first = env.step(torch.zeros_like(env.action))
        env.qpos[:,0] -= .02
        env.step(torch.zeros_like(env.action))
        env.qpos[:,0] += .02
        _,_,_,repeat = env.step(torch.zeros_like(env.action))
        assert (first['progress_reward']>0).all() and not repeat['progress_reward'].any()
        env.eval_task='step'
        env.reset_all()
        env.qpos[:,0] = 1.3
        for _ in range(26):
            _,_,_,extra = env.step(torch.zeros_like(env.action))
        assert not extra['success'].any(),'Bypassing the box counted as stepping'
        env.reset_all()
        with torch.inference_mode():
            env.step(torch.zeros_like(env.action))
        env.reset_all()
        assert not torch.is_inference(env.support_max)
    # Even a force at an early substep invalidates an otherwise successful arrival.
    env.eval_task='walking'
    env.reset_all()
    env.qpos[:,0] = 8.1
    env.hold[:] = 25
    def transient_contact():
        env.peak.fill_(2)
        env.forces.zero_()  # no contact at the last substep
    with patch.object(env,'_run_substeps',side_effect=transient_contact):
        _,_,done,extra = env.step(torch.zeros_like(env.action))
        assert done.all() and extra['failure'].all() and not extra['success'].any()
        assert extra['any_hand_contact'].all() and not env.ever_contact.any()
    print('PASS clean hold, no repeated-progress reward, step bypass rejection, contact failure and reset',flush=True)
    # Invalid actor outputs are terminal glitches, never successful trials.
    _,_,done,extra = env.step(torch.full_like(env.action,float('nan')))
    assert done.all() and extra['glitch'].all() and not extra['success'].any()
    write_json(ROOT/'out/no_hand_detector_checks.json',
               {'passed':True,'free_space_force_n':noise,'cpu_fixture_force_n':cpu_force,
                'gpu_fixture_force_n':gpu_force,'strict_threshold_n':1e-6,
                'hand_sensors':env.hand_sensor_count,'note':'Strict no-contact detector; meaningful-support classification remains provisional.'})
    print('PASS invalid-action gate; calibration saved',flush=True)


if __name__=='__main__':
    main()

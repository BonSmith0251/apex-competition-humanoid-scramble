"""Bounded GPU learning pilot for no-hand-24m, with retention and saved exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

from training.train_walk import WalkingRunner, StopTraining, replace_with_retry
from training.queue_training import ROOT, detached, write_json
from training.no_hand_audit import CANDIDATES
from training.ppo_config import train_cfg
from training.scramble.no_hand_env import NoHandEnv, REWARD, settings
from training.export_onnx import export


class PilotRunner(WalkingRunner):
    completed_updates = 0

    def log(self, locs, *args, **kwargs):
        self.completed_updates = locs['it']+1
        super().log(locs,*args,**kwargs)

    def save(self, path, infos=None):
        from rsl_rl.runners import OnPolicyRunner
        # rsl_rl normally sets this on the first learn(); we preserve initial weights too.
        self.logger_type = getattr(self, 'logger_type', 'tensorboard')
        info = {'family':'no_hand_pilot','stage':0,'passes':self.passes,
                'last_evaluation':self.last_evaluation,'timesteps':self.tot_timesteps,
                'completed_updates':self.completed_updates,'curriculum':settings(),'reward':REWARD,
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
        OnPolicyRunner.save(self,str(path)+'.tmp',info)
        if not replace_with_retry(str(path)+'.tmp',path):
            raise PermissionError(f'Could not publish {path}')


@torch.no_grad()
def evaluate(policy, env, seed=641001, heartbeat=lambda: None):
    memories = policy.memory_a.hidden_state, policy.memory_c.hidden_state
    was_training = policy.training
    tasks = {}
    try:
        with torch.random.fork_rng(devices=[0]):
            for task_index, task in enumerate(('walking','step','hard')):
                torch.manual_seed(seed+task_index)
                env.eval_task = task
                obs = env.reset_all()
                policy.eval()
                policy.reset()
                seen = torch.zeros(env.num_envs,dtype=torch.bool,device='cuda')
                keys = ('success','failure','glitch','distance','episode_steps','any_hand_contact',
                        'hand_impulse_ns','support_steps','push_count','episode_progress_reward','episode_support_reward','episode_costs')
                rows = {key:[] for key in keys}
                for step in range(env.max_episode_length):
                    obs,_,done,extra = env.step(policy.act_inference(obs))
                    first = done & ~seen
                    if first.any():
                        for key in keys:
                            rows[key].append(extra[key][first].float().cpu())
                    seen |= done
                    policy.reset(done)
                    if step%100==0:
                        heartbeat()
                    if bool(seen.all()):
                        break
                assert bool(seen.all()),'Evaluation must finish every episode'
                result = {key:float(torch.cat(value).mean()) for key,value in rows.items()}
                result['distance_p10'] = float(torch.quantile(torch.cat(rows['distance']),.1))
                result['episodes'] = env.num_envs
                tasks[task] = result
        return dict(tasks['walking'], tasks=tasks, walking_retention=tasks['walking']['success'],
                    step_retention=tasks['step']['success'],hard_success=tasks['hard']['success'],
                    any_hand_contact_rate=sum(t['any_hand_contact'] for t in tasks.values())/3,
                    glitch=max(t['glitch'] for t in tasks.values()),
                    stage=env.stage.name,stage_index=0,seed=seed,official_score=None,
                    prefix_success=None,benchmark='Small-scene walking/recovery pilot; not 24 m validation')
    finally:
        policy.memory_a.hidden_state,policy.memory_c.hidden_state = memories
        policy.train(was_training)


def transfer(policy,path):
    saved = torch.load(path,map_location='cpu',weights_only=False)
    weights = {k:v for k,v in saved['model_state_dict'].items()
               if k.startswith(('actor.','memory_a.','actor_obs_normalizer.')) or k=='log_std'}
    assert weights and all(torch.isfinite(v).all() for v in weights.values())
    policy.load_state_dict(weights,strict=False)
    policy.reset()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'out/no_hand_24m_pilot_training')
    parser.add_argument('--envs',type=int,default=1024)
    parser.add_argument('--eval-envs',type=int,default=128)
    parser.add_argument('--iterations',type=int,default=500)
    parser.add_argument('--eval-every',type=int,default=50)
    parser.add_argument('--max-hours',type=float,default=2)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--background',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.envs,args.eval_envs,args.iterations,args.eval_every = 16,8,2,2
    directory = args.run_dir.resolve()
    if not directory.is_relative_to(ROOT/'out') or min(args.envs,args.eval_envs,args.iterations,args.eval_every,args.max_hours)<=0:
        parser.error('Positive limits and a run directory inside out/ are required')
    if (directory/'STOP').exists() or ((directory/'status.json').exists() and not args.resume):
        parser.error('Existing run needs --resume; a STOP file must be removed explicitly')
    directory.mkdir(parents=True,exist_ok=True)
    if args.background:
        if (directory/'launch.json').exists() and not args.resume:
            parser.error('Run already launched')
        command = [sys.executable,'-u','-m','training.train_no_hand']+[v for v in sys.argv[1:] if v!='--background']
        print(f'Launched no-hand GPU pilot, child PID {detached(command,directory)}',flush=True)
        return
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(.35)
    deadline = time.monotonic()+args.max_hours*3600
    cfg = train_cfg()
    cfg['algorithm'].update(learning_rate=1e-4,entropy_coef=.003)
    write_json(directory/'status.json',{'state':'initializing','pid':os.getpid(),'stage':settings()[0]['name'],
                                     'note':'Compiling GPU pilot and evaluating starting actors'})
    write_json(directory/f"config_{time.strftime('%Y%m%d_%H%M%S')}.json",
               {'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'curriculum':settings(),'reward':REWARD,'ppo':cfg,'backend':'MuJoCo Warp',
                'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
                'practice_mix':{'walk_recover':.6,'step_8cm':.3,'hard_recovery':.1}})
    runner = None
    state = 'iteration_limit'
    try:
        env = NoHandEnv(args.envs)
        validation = NoHandEnv(args.eval_envs,seed=641001,evaluation=True)
        runner = PilotRunner(env,cfg,str(directory),device='cuda',run_dir=directory,deadline=deadline)
        baseline_path = directory/'starting_actor_comparison.json'
        reference_step = .9
        def heartbeat():
            if time.monotonic()>=deadline or (directory/'STOP').exists():
                raise StopTraining()
            write_json(directory/'status.json',{'state':'evaluating','pid':os.getpid(),'stage':env.stage.name,
                       'stage_index':0,'completed_updates':runner.completed_updates,'transitions':runner.tot_timesteps,
                       'last_evaluation':runner.last_evaluation})
        if args.resume:
            saved = torch.load(args.resume,map_location='cpu',weights_only=False)
            info = saved['infos']
            if info.get('family')!='no_hand_pilot' or info.get('reward')!=REWARD or info.get('curriculum')!=settings():
                raise ValueError('Resume requires matching no-hand pilot metadata')
            info = runner.load(str(args.resume),map_location='cuda')
            runner.completed_updates = info['completed_updates']
            runner.current_learning_iteration = runner.completed_updates
            runner.tot_timesteps,runner.passes,runner.last_evaluation = info['timesteps'],info['passes'],info['last_evaluation']
            torch.set_rng_state(info['torch_rng'].cpu())
            torch.cuda.set_rng_state(info['cuda_rng'].cpu())
            if baseline_path.exists():
                reference_step = json.loads(baseline_path.read_text())['reference_step']
        else:
            comparisons = {}
            for name,path in (list(CANDIDATES.items())[:1] if args.smoke else CANDIDATES.items()):
                print(f'BASELINE {name}',flush=True)
                transfer(runner.alg.policy,ROOT/path)
                measured = evaluate(runner.alg.policy,validation,heartbeat=heartbeat)
                comparisons[name] = measured
                print('BASELINE_RESULT '+json.dumps(dict(candidate=name,**measured)),flush=True)
            # Prioritize the weakest retained capability before the mean.
            selected = max(comparisons,key=lambda n:(min(comparisons[n]['success']/.95,comparisons[n]['step_retention']/.9),
                           comparisons[n]['success']+comparisons[n]['step_retention']+comparisons[n]['hard_success']))
            reference_step = max(r['step_retention'] for r in comparisons.values())
            write_json(baseline_path,{'candidates':comparisons,'selected':selected,'reference_step':reference_step,
                                     'checkpoint':CANDIDATES[selected],
                                     'sha256':hashlib.sha256((ROOT/CANDIDATES[selected]).read_bytes()).hexdigest()})
            transfer(runner.alg.policy,ROOT/CANDIDATES[selected])
            runner.last_evaluation = dict(comparisons[selected],completed_updates=0)
            print(f'SELECTED {selected}; starting GPU optimization',flush=True)
        if not (directory/'initial.pt').exists():
            runner.save(directory/'initial.pt')
        best,stale = -1.,0
        while runner.completed_updates<args.iterations:
            runner.learn(min(args.eval_every,args.iterations-runner.completed_updates))
            measured = evaluate(runner.alg.policy,validation,heartbeat=heartbeat)
            measured['completed_updates'] = runner.completed_updates
            step_target = max(.9,reference_step-.05)
            passed = measured['success']>=.95 and measured['step_retention']>=step_target and measured['hard_success']>=.85 and measured['glitch']==0
            runner.passes = runner.passes+1 if passed else 0
            measured.update(step_retention_target=step_target,consecutive_passes=runner.passes)
            runner.last_evaluation = measured
            with (directory/'evaluations.jsonl').open('a',encoding='utf-8') as file:
                file.write(json.dumps(measured)+'\n')
            print('VALIDATION '+json.dumps(measured),flush=True)
            runner.save(directory/f'evaluated_{runner.completed_updates}.pt')
            runner.save(directory/'last.pt')
            export(str(directory/'last.pt'),str(directory/'latest.onnx'))
            score = measured['success']+measured['step_retention']+measured['hard_success']
            if score>best+.005:
                best,stale = score,0
                runner.save(directory/'best.pt')
            else:
                stale += 1
            if runner.passes>=2 and args.eval_envs>=128:
                state = 'pilot_passed'
                break
            if stale>=5:
                state = 'review_needed'
                break
            runner.current_learning_iteration = runner.completed_updates
    except StopTraining:
        state = 'stopped'
    except BaseException as error:
        write_json(directory/'status.json',{'state':'failed','pid':os.getpid(),'error':repr(error)})
        if runner is not None:
            try:
                runner.save(directory/'recovery.pt')
            except Exception as save_error:
                print(f'Recovery checkpoint failed: {save_error}',flush=True)
        raise
    if runner is not None:
        runner.save(directory/'last.pt')
        export(str(directory/'last.pt'),str(directory/'latest.onnx'))
        write_json(directory/'status.json',{'state':state,'pid':os.getpid(),'stage':env.stage.name,'stage_index':0,
                   'completed_updates':runner.completed_updates,'transitions':runner.tot_timesteps,
                   'last_evaluation':runner.last_evaluation,
                   'note':'First learning pilot only; full 24 m curriculum has not passed.'})
    print(f'Pilot ended: {state}',flush=True)


if __name__=='__main__':
    main()

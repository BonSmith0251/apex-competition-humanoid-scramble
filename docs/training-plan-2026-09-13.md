# Box Scramble policy training plan

Assumption: the goal is to train a simulated humanoid policy for this repository's competition. This is a proposed implementation and experiment plan; training has not been run.

2026-09-13 implementation update: the walking/balance curriculum is now implemented
in [training/README.md](../training/README.md), using the installed MuJoCo Warp GPU
backend. The original planning notes below describe the starting point; follow the
training guide for the current run, checks, checkpoints, and resume commands.

Start by teaching the robot to cross the first clutter reliably. Develop the elevated-finish skill in short, separate practice episodes early, then combine the skills. Advance by measured results rather than a fixed number of training days.

## What we have today

- The current manifest is v0.1.5. Use executable code and the fixture for current behavior; parts of README.md and baseline/PROVENANCE.md describe older versions.
- The latest saved local run reports **0.2872 score, 13.2 m mean furthest position, and 0/12 completions** at seed 1 and 2,000 steps. See [the run record](review/baseline-run/README_RUN.md). This used MuJoCo 3.12.0; the referee Dockerfile pins 3.11.0, so remeasure on matching physics before treating it as a comparison baseline.
- Use `docs/review/baseline-run/walker22_from_baseline.onnx` as the initial reference. It walks with its legs, holds its arms at their default pose, and ignores terrain. The old `baseline/baseline.onnx` has the wrong interface.
- The repository has simulation, evaluation, and export tools, but no reinforcement-learning training loop or curriculum wrapper.
- The policy receives 136 observations and emits 22 joint actions every 20 ms. Actions are joint-position offsets: `target = DEFAULT_ANGLES + 0.25 * clip(action, -10, 10)`. They are not direct torques.
- Submission: float32 `obs[batch,136]`, `state_in[batch,256]` to `action[batch,22]`, `state_out[batch,256]`; ONNX size at most 15 MB.
- The fixture uses 12 instances, 2,000 steps (40 simulated seconds), and a 700-second suite budget. The running competition's supplied round input is authoritative; local evaluation does not enforce the referee's HTTP/wall-clock budget.

## What to train, in order

The thresholds below are proposed acceptance targets, not measured capabilities. For isolated skills, evaluate at least 100 episodes across held-out layouts and disturbances. Require the threshold on two successive evaluations before increasing difficulty.

| Stage | What the robot learns | How to practice | Advance when |
|---|---|---|---|
| 0. Establish a reference | Confirm the existing walker and simulator work | Rerun the saved walker; record failures and simulation throughput | Reproducible results, valid actions, and saved replays |
| 1. Preserve walking | Balance, move forward, turn, sidestep, recover from small disturbances | Flat practice scene; varied heading and lateral starting positions; gradually add wind | At least 95% reach the 8 m apron end without falling |
| 2. Clear clutter | Use the height scan to choose footing and routes | Start with a few low boxes and wide gaps; increase toward actual sampled sizes and density | At least 80% cross a 10 m practice field; full-course evaluation improves beyond the reference |
| 3. Handle contact | Push light obstructions, brace with arms, step over or detour | One light box blocking a path, then several; vary mass and approach angle | At least 80% pass the obstruction and continue walking |
| 4. Step up and land | Mount stable boxes, transfer weight, land without falling | Begin with low broad steps; progressively raise height and narrow footing; then introduce actual movable heavy boxes | At least 80% complete representative two-step sequences |
| 5. Reach the finish | Mount a tall starting foothold, traverse the leap chain, reach the platform | Short episodes near the finish; gradually approach exact course geometry | At least 70% finish from realistic approach states under the unchanged gates |
| 6. Connect the course | Switch naturally between routing, contact, and climbing | Full randomized 48 m course, mixed with earlier skill episodes | First held-out full-course completion, then target 50% completion across the validation suite |
| 7. Improve the score | Finish faster and more reliably | Full-course runs under the actual step cap and disturbances | Higher mean official score without a material drop in completion rate |

Run an early feasibility experiment for stages 4-5 after walking is stable. Do not spend the entire budget improving field traversal before discovering whether the finish is reachable.

The finish rises 1.6 m above the main floor. The fixed leap boxes have tops at 1.35 m: reaching the **first** tall box is a separate challenge from hopping between boxes. A policy trained only from a spawn on top has not solved the approach. Start from progressively earlier, physically valid approach states and ultimately from the floor.

Prioritize the fixed foothold route as an initial experiment because its geometry is repeatable. Its feasibility is unproven. Defer deliberate box stacking until simple contact and climbing work: the model has wrist/arm actuation but no actuated finger grasping. If the foothold route fails, inspect takeoff, first mount, landing, and terminal reasons before deciding whether to invest in repositioning boxes.

## How to train it

Use **recurrent PPO** as the first algorithm: collect simulated attempts, reward useful behavior, then update a policy to make successful actions more likely. Recurrence lets the policy use recent contact history when box mass and motion are not directly identified in the observation.

Implement one compact policy consuming all 136 observations. A reasonable initial design is an observation encoder, one 128-unit LSTM, and a 22-action head; its hidden and cell states fit exactly into the 256-value recurrent interface. A separate value network is used during training and omitted from export. This is a starting design, not a tuned winner.

Warm-start walking with imitation of the supplied walker on easy scenes, then reduce the imitation weight as PPO learns obstacles. The existing ONNX model is a teacher for action targets, not a checkpoint that can simply be resumed with an optimizer. `tools/make_walker22.py` provides a route to reconstruct the stock walker from original PyTorch weights if those are available. Keep arm exploration small initially and increase it during contact practice.

For recurrent PPO, preserve sequence order, use the correct initial hidden states for each sequence, and reset memory at episode boundaries. Start with 64-step training sequences; tune longer sequences if short memory limits contact or approach behavior. Use a maintained implementation as a reference rather than writing the algorithm from scratch: [PPO implementation details](https://iclr-blog-track.cleanrl.dev/2022/03/25/ppo-implementation-details/) covers core PPO and recurrent-policy handling.

Keep about 20-30% of practice episodes on already learned easier skills to detect and reduce forgetting. Increase one difficulty variable at a time: obstacle height, density, gap, or wind. Return to an easier level if success collapses.

## Rewards: what counts as a good attempt

The evaluator supplies an episode score, not a ready-made dense training reward. Add reward computation in the training wrapper while retaining the competition's score for evaluation.

- Reward new forward progress, using the increase in maximum x-position. Going backward and forward over the same ground must not keep paying.
- Give a substantial bonus for the actual `completed` terminal result. Use the official faster-finish score to refine speed once completion becomes repeatable.
- For isolated skills, add one-time subgoal rewards for passing an obstruction or reaching a stable intended foothold. Remove dependence on training-only subgoal information from the deployed actor.
- Penalize falls and out-of-bounds endings, with smaller regularizers for abrupt action changes and excessive effort. Track the separate reward terms so regularization cannot silently outweigh progress.
- Avoid a large survival bonus that pays the robot to stand still, an unconditional push reward that pays it to shuffle boxes, or a permanent upright/height target that prevents crouching and jumping.
- Keep all competition termination gates in the final training stage. In particular, the pelvis clearance ray and upright threshold can end a climbing attempt before a human would call it a fall. Inspect these failures explicitly.

Reward weights need short experiments. Compare behavior and held-out official scores, not training reward alone.

## Training code to build first

These are proposed new files, not commands that already exist:

1. `training/env.py`: adapt `ParkourSim` to the trainer's environment API, add rewards and metrics, and distinguish terminal failures from training-only truncations. Bootstrap value estimates for artificial rollout cuts; treat the competition's actual finite horizon consistently.
2. `training/curriculum.py`: create easy practice scenes and valid near-obstacle resets. Keep competition geometry unchanged for final evaluation. Reset physics, previous actions, progress counters, observations, and recurrent state consistently.
3. `training/policy.py` and `training/train.py`: recurrent actor/value models, imitation warm-up, PPO, checkpoint/resume, seed logging, and validation scheduling.
4. `training/export.py`: export deterministic actions and all required preprocessing/state updates into the ONNX graph; verify PyTorch/ONNX agreement over complete observation sequences.

Use independent simulator models per worker when changing wind or other model parameters. `_round_scene` caches a shared model within a process, and the simulator constructor writes `model.opt.wind`; multiple differently randomized environments must not overwrite each other's settings.

Match actuator ordering, observation scaling, PD gains, timestep, contact settings, and physics version to the referee. The code explicitly maps actuator order to joint addresses; a flat slice of joint state is incorrect for this robot.

## Compute and experiment budget

Hardware and available runtime are unknown. Begin with CPU MuJoCo rollouts using a small number of worker processes and measure transitions/second and memory on both easy scenes and the full box field. Policy updates can use a GPU if available, but this does not automatically accelerate the current simulator.

Estimate runtime before large runs: `hours = control_transitions / measured_transitions_per_second / 3600`, then allow for optimization, validation, and model compilation. Use an initial 100,000-transition pilot to check throughput, reward behavior, and whether learning starts; this is a diagnostic budget, not a completion estimate.

Only investigate GPU simulation if measured CPU throughput is too low for the available budget. MJX has backend differences and performance considerations, so benchmark the actual box-contact scene and test transfer back to the CPU referee before scaling up. See [MuJoCo's MJX documentation](https://mujoco.readthedocs.io/en/latest/mjx.html).

## Evaluation and checkpoints

Use separate training, validation, and final-test round seeds. Proposed split: training seeds from 1-9999, validation seeds 10001-10020, and final-test seeds 20001-20020. Never train on validation/test layouts. During iteration, use a fixed small validation subset; use all 20 validation seeds for milestone candidates and reserve final tests for selection completion.

Measure mean official score, completion rate, mean and lower-tail maximum x, falls, stalls, failure locations, completed-run duration, and evaluation wall time. Break results down by round seed; many instances on one seed share one layout and do not establish layout generalization.

Compare candidate and reference on identical seeds, episode caps, instance counts, and physics versions. Run more than one training random seed before claiming a method is reliably better. Save the best model by held-out official score, plus a recent resumable checkpoint.

For final candidates, verify ONNX shapes/dtypes/size, finite recurrent outputs, sequence parity with the training policy, and actual player/referee execution under its CPU and wall-clock limits. Local scores skip serving overhead and can overstate deployable performance.

## First concrete action

Rerun the compatible walker under matching dependencies, from the repository root:

```powershell
python -m tools.local_eval docs/review/baseline-run/walker22_from_baseline.onnx -n 12 --max-steps 2000 --seed 1 --json reference_seed1.json --record runs/reference_seed1
```

Then implement the training wrapper and easy walking/clutter curriculum. The first deliverable is a trainable, exportable policy that preserves walking and beats the reference across held-out seeds. The first behavior target is **reliably clearing the first clutter**, followed by reaching 24 m on at least 80% of validation episodes; completion remains the ultimate target.

# Training queue

**September 14 update:** walking and navigation have passed. Both prior pushing
runs were stopped and preserved. The active run is now
`out/pushing_arm_support_v3`, starting from revision 2's successful stage-2 checkpoint.
It teaches foot nudging, stable stepping, gradual hand reaching and mixed light/heavy
traversal, with evaluation every 50 updates. See [BOX_SKILLS_V3.md](BOX_SKILLS_V3.md).
The three-stage pushing description below documents the superseded first run.

The queue watches the current walking run and starts one follow-on run at a time:

1. `out/walking_balance` — current walking and balance curriculum.
2. `out/obstacle_navigation` — load the successful walking actor and learn box navigation.
3. `out/pushing_arm_support` — load the successful navigation actor and learn physical arm-assisted pushing.

The active configuration is [queue.json](queue.json). The background watcher is
[queue_training.py](queue_training.py); live state is in `out/training_queue/status.json`.
The watcher uses no GPU memory. Its single-instance lock prevents duplicate dispatch.

Each successor waits for the predecessor to exit successfully, publish `last.pt` and
`latest.onnx`, and record two passing evaluations at its final curriculum level.
Reaching a time/update limit, a crash, or a manual stop leaves the queue waiting with
`needs_attention`. It never treats an exhausted budget as learned capability. It will
notice a later successful manual resume without requiring another queue launch.

## Obstacle navigation

| Level | Practice scene | Goal |
|---|---|---|
| Sparse low boxes | 3 boxes, nominal height 0.22 m | Navigate to x=9 m in 18 s |
| Mixed footing | 6 boxes, nominal height 0.35 m | Navigate to x=12 m in 24 s |
| Dense navigation | 9 boxes, nominal height 0.50 m | Navigate to x=12 m in 26 s |

Box width, density, and height vary between levels and between boxes; positions and
yaw vary each reset within separated grid cells. Wind increases from 1 to 5 m/s.
These are local practice scenes, not the full 196-box competition distribution.
Boxes are free bodies. The height scan, overhead clearance, and hand rays use live
oriented box geometry, so perception follows boxes that slide or tip.

The reward favors new forward progress while keeping balance, permitting lateral
detours. Passing requires reaching the goal without falling or leaving the room,
then staying upright beyond it for half a second.

## Pushing and arm support (original run, replaced)

| Level | Main box | Passing requirement in addition to upright passage |
|---|---|---|
| Contact and brace | 0.60 m square, 0.42 m tall, 40 kg/m³ | Move box >=0.10 m; >=3 arm-contact control steps |
| Push and pass | 0.70 m square, 0.42 m tall, 85 kg/m³ | Move box >=0.25 m; >=5 arm-contact control steps |
| Arm-supported passage | 0.75 m square, 0.42 m tall, 130 kg/m³, plus 3 clutter boxes | Move box >=0.30 m; >=8 arm-contact control steps |

Contact means a measured force above 1 N between the target box and a wrist/forearm,
using MuJoCo contact sensors. Proximity alone does not satisfy it. A box displacement
is credited only after arm contact, and simply bypassing the target box cannot pass.
The arm action penalty is reduced to allow exploration. Contact and displacement
rewards are bounded/milestone based. Final evaluation requires the robot to continue
past the obstacle and remain upright, not just touch it.

The sensors are training reward instrumentation; the actor still receives exactly
136 observations and outputs 22 actions plus the 256-value recurrent state. Contact
sensor definitions follow [MuJoCo's contact sensor reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html#sensor-contact).

## Transfer, retention, and budgets

The successor copies the actor, GRU weights, observation normalization, and action
noise from its predecessor. It starts a fresh critic and optimizer for the new
reward function. Fifteen percent of training episodes retain the empty-room walking
task. Validation contains separate obstacle episodes and empty-room retention episodes.

Each level requires two consecutive evaluations with >=80% task success, >=90%
walking retention, and no physics glitches. Evaluation uses 128 complete episodes
per task and a separate held-out seed from training. Every 100 updates it saves an
evaluated checkpoint and exports ONNX with recurrent sequence parity verification.

Each new run is capped at **6 hours or 5,000 PPO updates**, with **1,024 training
worlds**. This is a maximum compute allocation, not a prediction of mastery. Later
levels compile different contact scenes, so throughput can differ from walking.
Full-course generalization and final pinned-referee evaluation remain later checks.

The existing walking run continues in its current process. Tests use separate small
run directories; their untrained smoke checkpoints do not feed the real queue.

## Operating the queue

From the repository root in PowerShell:

```powershell
# Inspect prerequisite states without starting jobs.
& D:\isaac_env\Scripts\python.exe -m training.queue_training --check

# Start the background watcher (already done for this queue).
& D:\isaac_env\Scripts\python.exe -m training.queue_training --background

# Pause queue dispatch. The currently running trainer continues its own budget.
New-Item -ItemType File out\training_queue\STOP
```

To stop an active trainer too, create `STOP` inside that trainer's run directory.
To restart queue dispatch, remove its exact STOP file and rerun the background
command. Each trainer's `status.json`, `console.log`, `evaluations.jsonl`, `last.pt`,
and `latest.onnx` remain in its own run directory.

To resume a follow-on run after a budget stop, remove its STOP file if present and
run, for example:

```powershell
& D:\isaac_env\Scripts\python.exe -m training.train_contact --family obstacle_navigation --run-dir out\obstacle_navigation --resume out\obstacle_navigation\last.pt --iterations 10000
```

The queue continues to wait until that run passes. To warm-start an intentional new
experiment manually, use `--warm-start` and a fresh run directory instead of `--resume`.

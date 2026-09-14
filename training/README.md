# Walking and balance training

Follow-on obstacle navigation and pushing/arm-support jobs are configured in the
[training queue](QUEUE.md).

This run teaches the 22-DoF G1 to stand, walk at controlled speed, correct heading,
and recover from small pushes. It uses the competition robot, PD control, 50 Hz
actions, and 136-channel observations on the empty room. Boxes and the elevated
finish are later work; this curriculum does not claim full-course completion.

| Stage | Practice | Passing held-out episodes |
|---|---|---|
| Standing balance | 5 seconds; near-zero velocity; small pose noise | 90% survive, drift <0.35 m, speed RMSE <0.20 m/s |
| Slow walk | 10 seconds; 0.5 m/s target; wind up to 1 m/s | 85% finish upright, travel >=3 m, speed RMSE <0.30 m/s |
| Steady walk | 14 seconds; 0.8 m/s; wind up to 3 m/s; heading offsets | 85% finish upright, travel >=8 m, speed RMSE <0.40 m/s |
| Push recovery | 16 seconds; 1.0 m/s; wind up to 6 m/s; velocity impulses every 3 seconds | 80% finish upright, travel >=11 m, speed RMSE <0.45 m/s |

All passing episodes must also keep mean absolute yaw and mean tilt below 0.25
radians, and lateral position within the stage limit. Speed RMSE includes sideways
velocity. Walking targets ramp up over the first second. Friction and initial
heading/lateral position vary increasingly with stage. Exact settings are in
[curriculum.py](curriculum.py).

Every 100 PPO updates, 256 evaluation worlds each run one complete episode with
deterministic actions and a held-out random seed. Two consecutive passing evaluations
advance the curriculum. Evaluation freezes observation normalization and preserves
training RNG and recurrent memory. Poor evaluation leaves the robot on the same
stage. Passing this suite is a development milestone, not an independent final test.

The initial job starts from fresh weights. The actor is a GRU with 256 memory values
and a 256/128 action head. It consumes the exact submission observations; no task
command is added to the actor input. The stage's target speed changes the objective
during training. The final actor is a forward walker, not a general commanded-speed
controller. PPO uses 32-step rollouts and five optimization epochs per update.

Rewards emphasize bounded velocity tracking, heading and upright balance, with small
penalties for lateral drift, joint action size, and abrupt action changes. Passing an
episode earns a bonus; falling loses reward. Increasing speed beyond the target does
not increase reward. Finite practice horizons terminate value returns; PPO's shorter
rollout boundaries still bootstrap. The critic receives time remaining and target
speed in addition to physics information; these are omitted from ONNX export.

## Installed environment

Detected on 2026-09-13: NVIDIA RTX PRO 5000 Blackwell, 48 GB; Python at
`D:\isaac_env\Scripts\python.exe`; PyTorch 2.7.0+cu128, MuJoCo/MuJoCo Warp 3.12.0,
Warp 1.16.0, rsl-rl-lib 3.1.2, tensordict 0.8.3. JAX was not installed in this
environment. The trainer calls the installed MuJoCo Warp backend directly through
PyTorch/Warp, which avoids requiring a new JAX environment. This is the backend
also used by MJX-Warp; see [MuJoCo's backend documentation](https://mujoco.readthedocs.io/en/latest/mjx.html).

The referee image currently pins MuJoCo 3.11.0. Local contract and short physics
checks use installed 3.12.0. Evaluate final policies in the pinned referee image
before treating scores as competition results; these versions are not asserted
to be identical.

## Commands (PowerShell, repository root)

```powershell
& D:\isaac_env\Scripts\python.exe -m training.check_walk
& D:\isaac_env\Scripts\python.exe -m training.train_walk --smoke --run-dir out\walking_smoke
& D:\isaac_env\Scripts\python.exe -m training.train_walk --envs 4096 --run-dir out\walking_balance
```

For a background run with no visible console, replace `training.train_walk` with
`training.launch_walk`; arguments are forwarded to the trainer. The launcher records
its command and child PID in `launch.json`, and the trainer records its actual PID
in `status.json`.

Default budget: at most 5,000 updates or six hours, checked after each update.
Training also stops when the final stage passes twice. Each update collects 131,072
control transitions at 4,096 worlds. Runtime is bounded, but mastery is not promised.
PyTorch has a 40% VRAM allocation cap; Warp allocates separately. Rendering is disabled.

Run files:

- `status.json`: current PID, stage, completed updates, throughput timing, latest evaluation.
- `console.log` / `stderr.log`: background launcher output.
- `config_*.json`: exact curriculum, optimizer settings, GPU and package versions.
- `model_*.pt`: periodic optimizer/model checkpoints (every 100 updates).
- `evaluations.jsonl`: full-episode validation metrics, including falls and physics glitches.
- `evaluated_*.pt`: evaluated checkpoints, before stage promotion.
- `last.pt`: resumable checkpoint after each evaluation or clean stop.
- `latest.onnx`: exported actor after each evaluation or clean stop, with a 64-step recurrent parity check.
- TensorBoard event files: reward, episode length, losses, action noise, and throughput.

To request a clean stop (after the current update/evaluation):

```powershell
New-Item -ItemType File out\walking_balance\STOP
```

To resume, remove that exact STOP file if present, then:

```powershell
& D:\isaac_env\Scripts\python.exe -m training.train_walk --envs 4096 --run-dir out\walking_balance --resume out\walking_balance\last.pt --iterations 10000
```

Resume restores weights, optimizer, curriculum and RNG, then starts fresh simulation
episodes; it is not a bit-exact continuation of in-flight rollouts. Existing run
directories cannot be overwritten accidentally without an explicit resume.

## Local source provenance

The initial simulator/control/ray implementation and export structure were adapted
from the user's existing `D:\work\humanoid_scramble\training` files on 2026-09-13.
The new curriculum, validation gates, reset corrections, runner, and checks live here.
The original files and sprint checkpoints are untouched. Robot assets retain their
existing Unitree license. rsl_rl and MuJoCo Warp remain installed dependencies, with
their own licenses; their library implementations are not vendored here.

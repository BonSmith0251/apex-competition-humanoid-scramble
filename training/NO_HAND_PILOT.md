# No-hand 24 m: first GPU learning pilot

The CPU baseline audit is complete: all three reference actors fell in all 40
full-scene attempts each. No actor reached 16 or 24 m. Those measurements remain
in `out/no_hand_24m`; the first learning run is separate at
`out/no_hand_24m_pilot_training`.

The pilot uses MuJoCo Warp and recurrent PPO with the existing 136-input,
22-action, 256-state policy. It compares the three saved actors on identical
held-out walking, 8 cm stepping and harder recovery episodes before selecting
starting weights. Selection first maximizes the weaker walking/stepping result,
then aggregate success including recovery. The critic and optimizer start fresh.

Practice is 60% walking toward x=8 m with initial heading variation, wind and
small velocity impulses, 30% genuine 8 cm step support followed by passage to
x=1.2 m, and 10% wider heading variation and stronger impulses. All physics,
actuator limits, arm collisions and actor observation dimensions are retained.
This is a small skill-acquisition scene, not the original prefix distribution.
Commanded braking, larger turns and later curriculum skills remain subsequent work.

Every physics substep measures the strongest contact for each hand/forearm and
environmental-geom pair. Any force above 1e-6 N fails the strict no-contact task.
Self-contact is excluded. Calibration fixtures check zero force in free space,
real positive CPU/GPU contact, complete environmental coverage, transient
substep contact, invalid actions and reset behavior. This strict detector does
not rely on the audit's provisional meaningful-support thresholds.

Rewards pay for new bounded forward progress, finite measured top-support
milestones, and clean stabilized completion. Waiting and backtracking do not
earn new progress reward. Stepping requires at least 5 consecutive control steps
of loaded foot contact on the box top, followed by 0.5 s upright beyond the exit.
The practice box retains its physical mass, friction and collision geometry.

Initial budget: 1,024 GPU worlds, at most 500 updates or 2 hours, with validation
every 50 updates. Each validation finishes 128 episodes per task. Two consecutive
evaluations require walking >=95%, stepping >=90% and within 5 percentage points
of the best baseline stepping actor, harder recovery >=85%, and no glitches.
Passing marks only `pilot_passed`. Five successive evaluations without improving
aggregate skill success stop at `review_needed`. Budget exhaustion is not mastery.

`last.pt`, `best.pt`, evaluated checkpoints and `latest.onnx` are saved. ONNX export
checks 64 recurrent steps, resets, finite outputs and the 15 MB size limit.
The dashboard at http://127.0.0.1:8766 samples every 60 seconds.

```powershell
& D:/isaac_env/Scripts/python.exe -m training.check_no_hand
& D:/isaac_env/Scripts/python.exe -m training.train_no_hand --background
# Clean stop after the current update or evaluation heartbeat:
New-Item -ItemType File out/no_hand_24m_pilot_training/STOP
# After removing that exact STOP file, continue a saved run:
& D:/isaac_env/Scripts/python.exe -m training.train_no_hand --background --resume out/no_hand_24m_pilot_training/last.pt --iterations 1000
```

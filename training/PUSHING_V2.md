# Pushing curriculum revision 2

The first pushing run stopped cleanly at 2,048 updates on September 14, 2026.
Its checkpoint, ONNX export, configuration, and evaluation history remain in
`out/pushing_arm_support/`. Twenty evaluations had no successful task episodes.
The navigation checkpoint is the source for the new actor; the critic and optimizer
start fresh because the reward objective changed. The new run uses
`out/pushing_arm_support_v2/`, which the queue and dashboard now track.

## Curriculum

| Stage | Box height | Box center x | Required arm contact | Required arm-driven forward movement | Completion |
| --- | ---: | ---: | ---: | ---: | --- |
| reach_and_contact | 0.85 m | 0.00 m | 3 control steps | None | Upright hold after contact |
| contact_and_brace | 0.70 m | 0.20 m | 3 steps | 0.03 m | Upright hold after pushing |
| low_box_push | 0.42 m | 0.35 m | 3 steps | 0.10 m | Upright hold after pushing |
| push_and_pass | 0.42 m | 1.20 m | 5 steps | 0.25 m | Upright beyond x=5 m |
| arm_supported_passage | 0.42 m | 1.20 m | 8 steps | 0.30 m | Upright beyond x=7 m |

The robot starts at x=-0.8 m. All completion holds last 25 control steps (0.5 s).
Earlier boxes are closer, taller, lighter, and have less spawn jitter. Later stages
restore the original low-box scene, mass, and wind difficulty. Each stage still
requires two consecutive evaluations with at least 80% task success, at least 90%
walking retention, and zero measured physics glitches. These are practice tasks;
they do not establish full-course performance or general arm-support mastery.

## Reward changes

`training/contact_curriculum.py:PUSH_REWARD` records the version and coefficients.

- Approach reward uses distance from a wrist to the moving box surface, not its
  center. Shaping is `8 * (0.99 * next_potential - previous_potential)`, with
  `potential = exp(-4 * distance)`. Reset potential comes from the actual reset
  geometry; terminal potential is zero. Holding position cannot farm this reward.
- Each of the required contact steps earns 2, capped at the stage requirement;
  reaching the requirement earns an additional 8 once. Contact is measured through
  the existing wrist/forearm force sensors, with a 1 N threshold.
- New forward box movement during arm contact earns 80 per meter, capped at 0.03 m
  rewarded in one control step. Foot-only movement, later coasting, and repeated
  back-and-forth movement over already traversed ground earn nothing.
- Onward walking earns 4 per meter only after the interaction requirements are met,
  only in passage stages, and only up to the finish position. Contact-only stages
  have no forward walking reward.
- Interaction episodes have a 0.01 per-step time cost, posture/control penalties,
  a 5-point unsuccessful timeout penalty, 30-point success bonus, and 20-point
  failure penalty. There is no positive survival reward in interaction episodes.
- The 15% empty-room retention episodes retain the existing walking reward and
  still require walking to the stage's goal position.

The previous objective paid about 90 per second at 1.2 m/s, versus 3 once for arm
contact and 0.5 for a 10 cm push. Revision 2 removes that mismatch instead of merely
raising the fall penalty. Directional arm-driven movement replaces the previous
metric, which credited displacement after any historical arm touch.

## Run and validation

The full run uses 1,024 training environments, 128 task evaluation environments,
128 separate walking-retention episodes, learning rate 0.0001, entropy coefficient
0.003, and evaluation every **50 updates**. The budget remains **5,000 updates or
6 hours**. Skill completion time is unknown; the dashboard ETA estimates budget
exhaustion. Early contact rate, wrist distance, and push rate are now saved in the
evaluation records to distinguish exploration from a stalled policy.

Checkpoint metadata records reward version and coefficients. Exact resume rejects
incompatible rewards/curricula; an intentional change uses a fresh run directory
and `--warm-start`. After this run saves a checkpoint, `--resume` continues revision
2 with its optimizer state.

```powershell
& D:\isaac_env\Scripts\python.exe -m training.check_contact --all-levels
```

Checks cover CPU/GPU perception, real contact-force sensors, all curriculum scenes,
reset after inference, no reward for bypassing/idle behavior, contact-stage
completion, and exclusion of foot-only and repeated box motion from push credit.
An independent smoke run also checks PPO updates, evaluation, checkpoint metadata,
and ONNX recurrent export before the queued full run starts.

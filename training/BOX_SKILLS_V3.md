# Box interaction and traversal, revision 3

Revision 2 stopped cleanly at 1,719 updates; all its files remain under
`out/pushing_arm_support_v2/`. The new run is `out/pushing_arm_support_v3/`.
It warm-starts the actor from **evaluated_300.pt**, the saved stage-2 policy with
98.4% success and 100% walking retention, rather than the later struggling policy.
The value network and optimizer start fresh. Configuration, reward version, source
checkpoint and evaluation results are saved with the new run.

## Sequence

| Stage | Geometry and physics | Completion criterion |
| --- | --- | --- |
| Foot nudge | 12 cm tall, 60 cm wide, 1.73 kg box | 2 measured foot-contact steps; 3 cm foot-driven movement; upright hold |
| Foot push | 20 cm tall, 60 cm wide, 3.60 kg box | 3 foot-contact steps; 8 cm movement; upright hold |
| Stable stepping | 8, 16, then 24 cm tall boxes; density 1,200 kg/m³ | At least 5 consecutive control steps supported on top, then upright passage |
| Gradual hand reaching | 65, 60, 55, 50, 46, then 42 cm tall boxes | 3 arm-contact steps; 3 cm movement; upright hold |
| Mixed traversal | Identical 16 cm boxes weighing 2.88 or 69.12 kg | Upright passage, with at least 80% success in each mass group |

All upright completion holds last 25 control steps (0.5 seconds). Stepping support
requires measured foot/box contact over 20 N, a foot above the box top and within
its footprint, a nearly upright box, and no robot failure. Touching the box's side
does not qualify. Boxes remain free bodies, including the heavy stepping boxes.

The hand stages keep the same box position, width, density, jitter and push distance
while lowering the height in increments of 4–5 cm. This separates reaching changes
from increasing push distance or changing approach distance.

## Rewards and perception

Foot tasks use foot proximity and actual foot contact; hand-only movement cannot
pass them. Foot and arm metrics are logged separately. Repeated movement over the
same ground does not generate additional push credit. Waiting has no positive
survival reward in interaction episodes.

Stepping rewards bounded progress and attaining a short sustained top-support
milestone. It does not require displacing the box. Mixed traversal rewards progress
and reaching the exit, with no compulsory nudge or pushing bonus: pushing, stepping,
or going around may all succeed. This matches the competition's progress/completion
objective better than requiring arm contact everywhere. It does not yet constitute
an explicit jumping curriculum.

In mixed episodes one of two identical free boxes is selected with equal probability;
the inactive box is parked beyond the practice course. Their dimensions, active
position distribution, orientation distribution, and appearance are identical.
Only density and its associated course friction differ. The policy receives the
unchanged 136-channel sensor observation and recurrent state, without object IDs,
mass labels, or contact-force channels. Movement must be inferred over time.
Independent light/heavy evaluation scores prevent aggregate success from hiding
failure on one group. Passing these tasks is not proof of explicit mass classification.

## Retention and operating limits

Fifteen percent of training episodes use the existing empty-room walking objective.
Two consecutive evaluations must pass the current skill (80%), walking retention
(90%), and zero simulation glitches. The original 70 cm hand task is also checked
at candidate promotions and every 250 updates; `hand_retention` is a diagnostic,
not a promotion gate. A dash in the monitor means it was not checked in that sample.
Earlier stage checkpoints remain available; current performance on all earlier
stages is not implied by their historical pass records.

The run uses 1,024 parallel worlds, 128 evaluation episodes plus walking retention,
evaluation every 50 updates, and a 5,000-update / 6-hour compute limit. The monitor
at http://127.0.0.1:8766 follows the new directory automatically every minute.

Checks:

```powershell
& D:\isaac_env\Scripts\python.exe -m training.check_contact --all-levels
& D:\isaac_env\Scripts\python.exe -m training.check_adaptive
python -m unittest training.test_queue training.test_monitor
```

These cover physical arm/foot sensors, CPU/GPU ray parity, every stage's physics,
foot-only completion, top-support gates, identical observations for different masses,
different physical responses to the same applied force, and optional contact during
mixed traversal. An independent short PPO run checks checkpoint/export before launch.

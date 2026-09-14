# No-hand policy: reliable, fast passage through the first 24 m

**Status: started, September 14, 2026.** The user authorized starting this plan.
Stage 0 begins with matched full-scene baseline measurements in `out/no_hand_24m`,
using `python -m training.no_hand_audit --background`. The monitor at
http://127.0.0.1:8766 samples and refreshes every 60 seconds. Optimizer training
follows the baseline audit, detector calibration, retained-skill checks and pilots;
those gates are not yet passed. Hand-assisted climbing and the elevated finish are deferred.

**Execution update:** all 120 baseline attempts are complete, with no 16/24 m
arrivals. Strict contact-detector fixtures passed on CPU and GPU. The first GPU
learning pilot is implemented in [training/train_no_hand.py](../training/train_no_hand.py),
with walking/recovery and 8 cm stepping rehearsal. See
[NO_HAND_PILOT.md](../training/NO_HAND_PILOT.md) for its scope, budgets and gates.
The pilot automatically compares starting actors, selects weights and trains;
it does not require another manual launch between comparison and optimization.

## Objective and scope

Train one recurrent policy to walk, run, choose routes, step onto/over boxes, jump,
land and recover from disturbances while reaching **world x = 24 m** without using
hands or forearms for environmental support or pushing. The robot starts at x=-0.8 m,
so the required forward displacement is 24.8 m, not 24 m from its spawn.

Interpret "no-hand" as **no external hand/forearm assistance**. Arms may move for
balance and angular-momentum control; do not remove their mass, disable collision,
freeze joints, or alter the robot. Keep the 22-action interface. If fully fixed
arms are desired later, treat that as a separate ablation.

Foot nudging is permitted when useful but is not a required action on every box.
Likewise, a safe detour or step can be preferable to a jump. "Recovery" means
recovering balance from a shove, slip, near-stumble or imperfect landing before
the competition declares a fall. Getting up after a terminal fall cannot rescue
that scored attempt and is outside this model's scope.

## What high score means at 24 m

The official room is 48 m long. Its [progress definition](../env/sim.py) is
`(furthest_x - START_X) / (ROOM_LENGTH - START_X)`, clipped to [0,1]. At x=24 m:

`progress = (24 + 0.8) / (48 + 0.8) = 0.5082`

The [official scorer](../env/scoring.py) awards a speed bonus only for actual
full-course completion, including the elevated finish. Crossing 24 m is not that
completion. Faster arrivals at the same partial distance do not directly increase
official partial-progress score, although they help within evaluation time limits.
Do not report the 24 m milestone as an official `completed` result or renormalize
official progress to make it look like full-course success.

Use two separately labeled reports:

1. **24 m benchmark:** success rate, time to arrival, recovery quality and no-hand
   compliance. This is the main development target.
2. **Official evaluation:** unchanged scoring and termination over the real course.
   If a policy stops around 24 m, expect an official partial-progress ceiling near
   0.508. Progress farther than 24 m must be reported as such, not credited to a
   completed 24 m-only competition.

Rank candidate models by **reliable passage first, then speed**: no invalid physics
or hand assistance; higher 24 m success; stronger worst-layout/lower-tail progress;
then lower median and tail completion times. Do not prefer a fast but brittle model
because its successful episodes alone look impressive.

## Course fidelity and milestone

The existing generator has an 8 m apron and a mixed box field thereafter. The climb
sampling band begins at x=24 m. Thus the initial focus is approximately 8 m of clear
approach plus 16 m of clutter, without solving the dedicated later climbing route.
Boxes near the boundary may extend into the approach or move across it.

Generate the original seeded course first. For definitive validation, keep its
geometry, boxes, masses, friction, wind, boundaries and sensor readings unchanged.
Use a training-wrapper milestone at x=24 m rather than shortening `ROOM_LENGTH` or
changing the actor's distance-to-finish observation. Simplified short scenes are
for skill acquisition, not claims of prefix performance.

If GPU training uses a cropped scene, retain all objects that can intersect the
prefix, enter its sensor range, or affect it dynamically. A fixed small crop margin
is not automatically sufficient for freely moving boxes. Validate against the full
generated scene and measure any behavioral discrepancy.

Proposed prefix success: reach x>=24 m, remain upright without prohibited assistance
for another 0.5 seconds, and remain in bounds. Measure crossing time and stabilized
completion time separately. Do not force an abrupt stop at the line; preserve room
and geometry beyond it for the recovery interval. Begin with a 40-second benchmark
cap, limited by any smaller actual evaluation horizon. This is a development cap,
not a change to the official supplied round limits.

## Starting model and architecture

Evaluate the successful navigation actor and saved foot-nudge/8 cm stepping actors
on the same no-hand 24 m validation set. Choose the best balanced starting point
from measured prefix performance, rather than choosing the latest checkpoint or
the winner of a different isolated task. Preserve those references.

Use one deployed policy with the current recurrent-PPO architecture: a 256-state
GRU, the 136-input observation contract, and 22 output actions. Retain the current
ONNX/state interface and size limit. Separate skill teachers are optional tools for
training; multiple deployed experts and a selector are not required for this first model.

## Curriculum

All heights and speeds below are proposed initial targets, subject to physics and
learning checks. Advance by measured outcomes, not a fixed number of updates.

| Stage | Practice progression | Required capability |
| --- | --- | --- |
| 0. Audit the base | Flat walking, existing stepping, short clutter and no-hand contact checks | A valid reference, correct measurements and useful starting weights |
| 1. Walk, turn and recover | Forward/lateral motion, turns, braking; then modest wind and brief pushes | Reach commanded local directions, stop safely, and recover before a terminal fall |
| 2. Run on clear ground | Increase target speed gradually, e.g. 0.8 → 1.2 → 1.6 m/s; test 2.0 m/s only if stable | Faster apron crossing with controlled acceleration, braking and turns |
| 3. Step and descend | Broad stable boxes: 8, 10, 12, 14, 16 cm; then 20 and 24 cm | Top-foot placement, weight transfer, step-down, stable landing and continued walking |
| 4. Hop and land | Tiny flat hops with 3–5 cm foot clearance; forward hops of 10, 20, then 30 cm | Verified takeoff, controlled landing and walking recovery |
| 5. Clear low obstacles | 5, 10, then 15 cm obstacles; consider 20 cm only after success; widen/grow gaps separately | Clear the obstacle during the hop, land in a safe region, and recover without hands |
| 6. Local route selection | Open passages, staggered clutter, forks, blocked openings and short dead ends | Turn to inspect, choose a feasible route, back out when blocked, and replan |
| 7. Uncertain footing | Same-looking movable/stable boxes; vary mass first, friction next, then both | Use stable footing, recover from shifting support, or nudge/detour when appropriate |
| 8. Connect short segments | Fresh-start and continuation episodes at 8, 12, 16, 20, then 24 m milestones | Switch naturally between running, walking, stepping, jumping and rerouting |
| 9. Robust 24 m passage | Original prefix distribution, many layouts, actual randomization ranges | Reliable passage across seeds and disturbance combinations |
| 10. Improve speed | Maintain earlier tasks and difficult layouts while optimizing complete prefix attempts | Reduce arrival time without sacrificing success, no-hand compliance or lower-tail progress |

Stages 3–7 should retain interleaved practice of one another after they are introduced.
Do not require every route to exercise every skill. Test jumping and stepping in
dedicated drills to prove the capabilities; allow the quickest reliable alternative
in the mixed course. Taller or unstable obstacles can be routed around instead of
forcing an unproven jump height.

The previous jump from 8 to 16 cm stepping difficulty did not work. Use smaller
height increments, keep placement/width/resistance fixed initially, and inspect
actual foot placement and support measurements before increasing difficulty again.

## Pathfinding with the available sensors

The actor has a sparse local scan, not a global occupancy map or a list of boxes.
Its height scan covers only about 1.6 m forward and 0.5 m either side in its current
yaw frame. Plan for **local route selection with memory and active observation**:

- Turn or sidestep to inspect candidate openings before committing.
- Remember recently blocked directions and moving support surfaces through recurrence.
- Prefer sufficient clearance and a stable landing area over the shortest geometric path.
- Allow temporary sideways/backward motion to escape a dead end; do not require
  monotonically increasing x at every step.
- Train examples where the visually closest opening is blocked farther ahead, with
  changed layouts so a fixed left/right preference cannot solve all cases.

At higher speed, require evidence that the visible distance is enough to choose an
action, brake or turn. Speed should decrease near uncertainty and clutter. Do not
claim global shortest-path planning from local-sensor success. An offline planner
may supply training demonstrations or a comparison bound, but hidden world geometry
must not enter the deployed actor unless it can be reconstructed from allowed inputs.

## No-hand success, landings and recovery

During evaluation, measure hand/wrist/forearm contacts with external surfaces.
Substantial or sustained assistance invalidates a no-hand success; calibrate force
and impulse thresholds above numerical noise before training. Report any-contact
and meaningful-support rates separately, inspect edge cases, and keep collisions
physically active. Do not mask prohibited contact by simply omitting its reward.

For jump drills, verify a real takeoff with both feet clear of support, correct
obstacle clearance, and a landing on the intended surface. A short airborne event
elsewhere followed by bypassing the obstacle is not clearance. For stepping, require
top support and weight transfer rather than side contact. Neither drill requires
moving the box unless the task is explicitly foot nudging.

Require at least 0.5 seconds of controlled upright support after landing, then
1–2 m of continued walking where possible. Later validation should include a
one-second stability interval. Log foot slip, box motion, impact load, body tilt,
landing velocity and recovery duration; choose detailed thresholds from valid
baseline motions and the robot's unchanged actuator limits.

Recoveries include small shoves, slips, partial foot placement and slightly imperfect
landings. Begin with disturbances the existing balance controller can survive and
increase one variable at a time. Do not respawn a fallen robot and count that as
recovery within the original episode.

## Rewards: passage before speed

Use bounded new forward progress and clean milestone completion as the main reward.
Add limited task-specific shaping during skill acquisition: valid top support,
one successful takeoff, correct landing region and stable recovery. Reward progress
around an obstacle, not contact itself. Keep regularization on abrupt controls,
unnecessary effort, excessive impact and prolonged stalls.

Avoid positive survival rewards that pay for waiting, unconditional running rewards
that pay for passing the wrong drill, repeated rewards for the same displacement,
and permanent incentives to hop or kick every box. Maintain a meaningful completion
bonus relative to accumulated shaping. Record reward components so their scales
can be checked against complete successful and failed trajectories.

Temporary backtracking for route finding must be affordable. Penalize sustained
lack of useful progress over a window, rather than every backward step. Increasing
historical maximum x must not pay repeatedly for the same ground.

Once success is reliable, add bounded time-to-completion incentives and train faster
approaches to clear sections. Preserve the same evaluation gates. This improves the
24 m speed benchmark; it does not create an official partial-progress speed bonus.

## Advancement, rehearsal and model selection

Proposed practice mix: **60% current task, 30% earlier skills, 10% mined difficult
cases**. Include walking/turning, stepping, landing and recovery in actual rehearsal,
not just diagnostic evaluation. Begin prefix episodes early and increase their share
as skills mature, keeping at least 25–30% rehearsal when optimizing speed.

For skill promotions, run at least 128 complete held-out episodes across multiple
layouts and initial conditions, twice consecutively. For prefix milestones, use
at least 20 independently generated layouts with multiple disturbances per layout.
Keep a separate final-test set of at least 50 unseen layouts and report uncertainty,
not only one aggregate percentage.

| Gate | Proposed target |
| --- | --- |
| Walking, basic stepping and elementary landing drills | At least 95% success |
| Newly introduced harder jump/route drills | At least 85%, progressing toward 90% before dense integration |
| Walking retention | At least 95% |
| Earlier learned skills | At least 90%, with no more than a 5-point drop from the verified reference |
| First robust 24 m milestone | At least 90% clean no-hand completion within the benchmark cap |
| Entry to speed optimization | At least 95% clean completion across the validation layouts |
| Speed target after reliability | Try median stabilized arrival <=25 s and 90th percentile <=35 s; tighten only if reliability holds |
| Physics glitches, invalid actions, meaningful hand assistance in successful trials | Zero observed cases |

These are experiment targets, not guarantees. Zero observed failures does not prove
zero underlying risk. Count all attempts in success rates; show completion times
alongside those rates so failed runs cannot disappear from a speed comparison.

Freeze promotion when retention falls. Increase rehearsal, insert an easier
intermediate level or restore the last balanced checkpoint. Evaluate before further
training rather than allowing thousands of updates on a visibly stalled stage.
Review after 3–5 evaluations without improvement in any leading skill metric;
this is an investigation trigger, not an automatic reward rewrite.

## Reports and final checks

The future dashboard should show current stage and budget, 24 m success, 8/12/16/20/24 m
reach rates, median and tail arrival time, failures by location, no-hand compliance,
landing/recovery rates, route stalls, retained skills, and the separately labeled
official score. Store replay examples of best, typical and failed attempts.

Compare checkpoints on identical course seeds, instance conditions, step caps and
physics versions. Include light and resistant boxes, left/right route choices,
shifting footholds, and both low- and high-density layouts. Validate final candidates
against the original full scene and actual CPU/player/referee path, including ONNX
sequence parity, recurrent resets, allowed interfaces and real wall-clock limits.

## Compute and next decision

The available RTX PRO 5000 Blackwell has 48 GB VRAM. Keep the existing MuJoCo Warp
and recurrent-PPO stack as the implementation starting point. Benchmark small
scenes and the actual prefix separately; 1,024 worlds was workable previously but
is not an established fit or throughput for the dense prefix.

Begin a future implementation with detector tests, short physics/learning pilots
and baseline prefix evaluations. Estimate runtime from measured simulation,
optimization, compilation and validation costs. Choose budgets per milestone after
those measurements; no credible high-score or mastery ETA exists yet.

**Execution was authorized on September 14. Stage 0 baseline measurement is the first
active job; later curriculum stages remain gated by evidence. The previous
hand-assisted plan remains deferred, not deleted.**

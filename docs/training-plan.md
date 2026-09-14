# Box Scramble curriculum: stepping, jumping, and hand support

**Current priority:** the next model is limited to no-hand passage through x=24 m.
See [the new no-hand 24 m plan](no-hand-24m-plan.md). The hand-assisted curriculum
below is retained for a later model and is not the active training proposal.

**Design only — September 14, 2026.** This update changes the plan, not the
training code or processes. Training stays stopped; the deleted queue configuration
is not restored. All proposed heights, thresholds, and practice proportions below
require feasibility checks before implementation. No new run is scheduled.

The robot should choose how to cross an obstacle: walk around it, step over it,
use it as footing, nudge it aside, jump, or use its hands during mounting and landing.
Stepping and controlled jumping are priorities. Pushing and hand contact are useful
options, not actions to perform at every box.

The [original plan](training-plan-2026-09-13.md) is archived. [Revision 3](../training/BOX_SKILLS_V3.md)
documents the existing implementation, which does not implement this proposed jump curriculum.

## Constraints and evidence

- [Competition scoring](../env/scoring.py) rewards progress, completion and faster
  completion. It gives no separate bonus for pushing, touching or jumping.
- The policy gets the existing 136 observations: robot state, a 9×5 local height
  scan, seven overhead rays and two hand-distance rays. It receives no separate
  box identities, mass labels, colors or direct contact-force channels. Its
  256-value recurrent state can carry interaction history.
- Boxes are separate free bodies. Mass, friction, geometry and placement jointly
  determine movability and support stability. Heavy does not automatically mean safe footing.
- Arms and wrists are actuated, but fingers cannot grasp. Hand assistance means
  contact/bracing with the available geometry, not gripping an edge with fingers.
- Keep the competition's physics, control limits, upright and clearance gates.
  Do not relax fall detection simply to make a mount appear successful.

| Checkpoint | Result recorded at that time | Role in a future experiment |
| --- | --- | --- |
| `out/pushing_arm_support_v2/evaluated_300.pt` | 98.4% hand-push success; 100% walking retention | Hand-skill reference |
| `out/pushing_arm_support_v3/evaluated_100.pt` | 100% foot-nudge, walking and hand-retention evaluation success | Candidate starting actor retaining both contact skills |
| `out/pushing_arm_support_v3/evaluated_700.pt` | 92.2% 8 cm stepping success; 100% walking retention; 0% hand retention | Stepping reference, not an all-skills policy |

These are saved evaluation results, not proof of generalization. Re-evaluate the
candidates on held-out resets before selection. The latest revision-3 run stopped
at update 3,130 on the 16 cm stepping stage. Its latest evaluation showed foot
contact but no qualifying top support and 0% success. Review the motion and support
detector before treating this as a physical height limit.

Use the foot-nudge checkpoint as an initial combined-skill candidate. A stepping
teacher may help recover that skill; loading or averaging checkpoint weights is
not a method for combining capabilities.

## Proposed curriculum

Start each drill with one obstacle, broad footing, a clear landing area and no wind.
Increase one difficulty variable at a time. Hand-support preparation can be practiced
alongside elementary locomotion before combining it with jumping.

| Phase | Practice progression | Passing behavior |
| --- | --- | --- |
| 0. Re-establish the base | Walking, balance recovery, easy foot nudge and the previously passed hand task | Confirm retained skills and correct contact/support measurement |
| 1. Probe and choose | Easy light boxes, then identical geometry with contrasting resistance | Nudge with foot or hand when useful; respond to movement or resistance; stay balanced |
| 2. Stable stepping | Broad boxes at 8, 10, 12, 14, 16 cm; then 20 and 24 cm if successful | Foot placement on top, load transfer, step-down and upright continuation |
| 3. Landing preparation | Controlled step-downs from broad 5 cm ledges, then 10 and 15 cm | Absorb descent, settle and resume walking without falling |
| 4. Small hops | Flat-ground hops with roughly 3–5 cm foot clearance and little forward travel | Both feet leave support, then make a stable landing |
| 5. Forward hops | Clear landing regions; proposed travel targets 10, 20, then 30 cm | Control takeoff, land in the intended region and recover |
| 6. Low-obstacle jumps | Clear obstacles 5, 10, then 15 cm high; try 20 cm only after success | Clear the obstacle during the jump and land beyond it |
| 7. Hand-support preparation | Begin near a known reachable 65–70 cm hand surface; lower in 4–5 cm increments; practice controlled knee bending | Establish useful support without collapse or reliance on finger grasp |
| 8. Hand-assisted takeoff | Stable broad box; first mount height selected by feasibility checks, with 30–40 cm as candidate targets | Brace, unload the feet, propel toward the foothold, reposition/release hands and establish stable foot support |
| 9. Hand-assisted landing | Already successful mounting heights with small approach variations | Use hand contact to stabilize landing, transfer support to feet, then release and recover |
| 10. Combined higher-box mount | Combine takeoff and landing assistance; increase height by 2–5 cm; consider 45–50 cm only if feasible | Complete approach, assisted mount, landing and recovery under unchanged limits |
| 11. Mixed route selection | Mixed height, mass, friction, gaps and alternative paths | Choose stepping, nudging, jumping, hand support or a detour based on successful passage |
| 12. Full course and finish | Approach actual finish geometry from progressively earlier valid states, then from the course start | Improve held-out official completion and score |

The hand-assisted height targets are hypotheses, not a promised capability envelope.
Select the first actual height by checking joint reach, body clearance, contact,
balance and landing geometry. A higher surface can be easier for the hands to reach
but harder for the feet to mount; those are separate difficulties.

The course finish rises 1.6 m above the main floor. Small-box mastery does not imply
a direct 1.6 m jump. Approaching and mounting the intermediate footholds requires
its own feasibility work using the actual course geometry.

## Hand assistance during takeoff and landing

Train the components separately before requiring the complete sequence:

1. **Prepare and brace:** approach a reachable stable edge/top, bend the legs and
   place a hand where the reaction force can assist support. Brushing a box is insufficient.
2. **Assist takeoff:** coordinate leg extension and arm support as the feet leave
   their original support. A hand may remain in contact: this is an assisted mount
   or vault, not necessarily a fully unsupported ballistic jump.
3. **Clear and reposition:** move the feet toward the landing region while controlling torso tilt.
4. **Assist landing:** allow continuing or renewed hand contact to stabilize foot
   arrival. This gets a separate drill so takeoff assistance does not stand in for landing skill.
5. **Recover:** transfer support to the feet, release unnecessary hand contact,
   settle and continue walking. Hanging indefinitely does not pass.

Mandatory hand milestones belong only in isolated assistance drills. In mixed
navigation hands are optional; not every maneuver needs them in both phases.
Compare assisted and unassisted behavior on the same cases and retain assistance
when it improves completion, fall rate or time.

## Success definitions and advancement

Track the sequence of events and support surfaces, not only height or contact counts.

- **Unassisted jump:** confirm unloading plus both feet clear of their support for
  an initial minimum of roughly 40–60 ms. Exclude ordinary single-leg swing and
  falling off a ledge. Record takeoff and landing locations.
- **Assisted mount:** both feet leave their original support with useful hand
  assistance during the intended phase. Hand contact during this transition is allowed.
- **Obstacle clearance:** foot trajectories clear the obstacle and reach the correct
  destination. Hopping elsewhere then walking around does not pass a clearance drill.
- **Stable landing:** verify foot support on the intended surface and controlled,
  upright recovery for at least 0.5 seconds, extending to 1 second for later validation.
  Then demonstrate 1–2 m of resumed walking where the scene permits.
- **Useful hand support:** validate contact location and reaction force in the correct
  phase, followed by a successful transition. Calibrate load thresholds and impact
  limits using valid baseline motions and actuator limits. Never reward maximum force.

Evaluate at least 128 complete episodes spanning multiple held-out layouts/resets,
twice consecutively, before promotion. Proposed starting gates:

| Metric | Target |
| --- | --- |
| Elementary hop/landing success | At least 90% |
| Harder assisted-mount success | At least 80% |
| Falls in elementary landing drills | At most 5% |
| Walking retention | At least 90% |
| Relevant earlier skills | At least 80%, with at most a 10-percentage-point drop from their verified reference |
| Invalid actions and simulation glitches | Zero |
| Mixed-resistance passage | At least 80% separately in light and resistant groups |

Report takeoff, clearance, landing and recovery rates separately. Also track landing
speed, peak contact load, torso tilt, hand use in each phase, box translation/rotation,
and time spent unsuccessfully pushing. Inspect failure videos before raising difficulty.

## Reward design

Make the completed sequence the main reward. Early shaping may pay for bounded
approach progress, one verified takeoff, reaching the landing region, brief useful
support and stable recovery. Stop paying after each milestone is achieved.

Penalize falls, uncontrolled landing, excessive impact, abrupt control changes and
prolonged failed attempts. Do not penalize all vertical motion or all contact: both
are necessary. Do not equate box displacement with useful support; moving a landing
surface away can make the maneuver worse.

Avoid rewards for repeated hopping during traversal, prolonged touching, or surviving
without attempting the task. In mixed scenes remove mandatory action-type milestones
and optimize progress, completion and time. A safe step should beat an unnecessary jump.

Numeric reward weights are deferred to implementation experiments. First compare
successful recorded/scripted transitions with waiting, incidental brushing, bypassing
a required drill and falling after takeoff. The bad examples must not outscore success.

## Prevent forgetting and test resistance honestly

Reserve a proposed **35% of practice for earlier skills**: 15% walking/balance,
10% stepping/landing and 10% hand/foot interaction. Use the other 65% for the current
task. Rehearsal must actually train on earlier scenes, not merely evaluate them.

Freeze promotion when a relevant retention gate fails. Increase rehearsal or restore
the last verified balanced checkpoint. Save both per-skill references and the best
combined actor. The observed loss of hand skill during stepping makes this a required
part of the next implementation.

For resistance learning, first vary mass at fixed shape and friction; then vary
friction at fixed mass; finally mix both with varied geometry. Use matching geometry
across resistance classes and held-out combinations. Do not reveal class labels to
the actor or require probing when an obvious clear route makes it unnecessary.

Start assisted mounts on stable broad surfaces. Add slight motion or lower friction
only after reliable landings. Later teach the robot to avoid unstable support. Passing
mixed traversal alone does not prove that the policy internally classifies box mass.

## Before any implementation or launch

Keep the existing MuJoCo Warp/recurrent-PPO stack and submission interface. The next
implementation proposal must cover contact/flight detection, valid resets, actual
rehearsal, retention gates and rollback, false-success tests, recurrent-state resets,
CPU/GPU agreement, checkpoint export, and dashboard landing/support metrics.

The RTX PRO 5000 Blackwell has 48 GB VRAM. The previous 1,024-environment setup is
a benchmark starting point, not a guaranteed speed or fit for new scenes. Select a
compute budget only after a short feasibility and throughput experiment, including
compilation and validation overhead. There is no credible mastery ETA yet.

**Next action requires a separate instruction to implement or start training.**

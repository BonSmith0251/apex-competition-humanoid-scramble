"""Walk around the scored course in MuJoCo's interactive viewer.

    python tools/explore.py                  # seed 495117 (the one in scene_seed495117.png)
    python tools/explore.py --seed 1         # the box field local_eval.py --seed 1 scores
    python tools/explore.py --seed 1 --live  # let physics run (the un-driven robot will collapse)

Same box field, same floor, same robot the referee runs (via tools/preview._lit_model, which only
adds lights and a visible end wall). Nothing here touches scoring.

Mouse:  left-drag rotate, right-drag pan, scroll zoom, double-click a geom to orbit it.
Keys:   1 start   2 field   3 climb half   4 leap chain / finish   0 overview   Backspace reset
        Space pauses/resumes physics in --live mode.  The viewer's own help is F1.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mujoco
import mujoco.viewer
import numpy as np

from env.course import (APRON_LEN, DASH_LEN, FIELD_LEN, FINISH_RISE, LEAP_COUNT, LEAP_GAP,
                        LEAP_SIDE, LEAP_TOP, PLINTH_TOP, ROOM_LENGTH, TRACK_HALF_W, build_course)
from env.sim import DEFAULT_ANGLES, FINISH_HEIGHT_TOL, START_X
from tools.preview import _lit_model

VIEWS = {   # key -> (lookat x, lookat z, distance, azimuth, elevation)
    "0": (ROOM_LENGTH / 2, 1.2, 44.0, 132.0, -22.0),
    "1": (START_X + 3.0, 1.0, 9.0, 150.0, -15.0),
    "2": (APRON_LEN + FIELD_LEN * 0.35, 1.0, 16.0, 135.0, -18.0),
    "3": (APRON_LEN + FIELD_LEN * 0.8, 1.2, 16.0, 135.0, -16.0),
    "4": (ROOM_LENGTH - 2.5, 1.6, 9.0, 120.0, -12.0),
}


def describe(seed: int) -> None:
    rng = np.random.default_rng([seed, 0xB0B])
    _, boxes, _ = build_course(rng)
    hx, _, _ = LEAP_SIDE
    leap_x0 = APRON_LEN + FIELD_LEN + DASH_LEN - LEAP_COUNT * (2 * hx + LEAP_GAP)
    print(f"seed {seed}: {len(boxes)} boxes, room {ROOM_LENGTH:.0f} m x {2 * TRACK_HALF_W:.0f} m, "
          f"floor top z={PLINTH_TOP:.2f}")
    print(f"  start        x={START_X:+.1f}")
    print(f"  apron        x=0 .. {APRON_LEN:.0f}   (clear)")
    print(f"  box field    x={APRON_LEN:.0f} .. {APRON_LEN + FIELD_LEN:.0f}   "
          f"(red climb stacks only in the second half)")
    print(f"  dash floor   x={APRON_LEN + FIELD_LEN:.0f} .. {ROOM_LENGTH - 1:.0f}")
    print(f"  leap chain   {LEAP_COUNT} boxes from x={leap_x0:.2f}, tops at z={PLINTH_TOP + LEAP_TOP:.2f}, "
          f"{LEAP_GAP:.2f} m gaps, centred on y=0")
    print(f"  platform     x={ROOM_LENGTH - 1:.0f} .. {ROOM_LENGTH:.0f}, top z={PLINTH_TOP + FINISH_RISE:.2f}")
    print(f"  COMPLETED when pelvis x >= {ROOM_LENGTH:.0f} AND pelvis z >= "
          f"{PLINTH_TOP + FINISH_RISE - FINISH_HEIGHT_TOL:.2f}  (|y| > {TRACK_HALF_W:.0f} = out of bounds)")
    for role in ("scramble", "push", "climb"):
        xs = sorted(b.cx for b in boxes if b.zone == role)
        if xs:
            print(f"  {role:9s} {len(xs):3d} boxes, x {xs[0]:5.1f} .. {xs[-1]:5.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=495117)
    ap.add_argument("--live", action="store_true", help="run physics instead of a frozen scene")
    args = ap.parse_args()

    describe(args.seed)
    model = _lit_model(args.seed)
    data = mujoco.MjData(model)
    data.qpos[0], data.qpos[2] = START_X, PLINTH_TOP + 0.793
    qadr = [model.jnt_qposadr[model.actuator_trnid[i, 0]] for i in range(model.nu)]
    data.qpos[qadr] = DEFAULT_ANGLES
    mujoco.mj_forward(model, data)

    state = {"paused": not args.live, "view": None}

    def on_key(key: int) -> None:
        ch = chr(key) if 0 <= key < 256 else ""
        if ch in VIEWS:
            state["view"] = VIEWS[ch]
        elif key == 32:      # space
            state["paused"] = not state["paused"]

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
        state["view"] = VIEWS["0"]
        while v.is_running():
            if state["view"] is not None:
                x, z, dist, az, el = state["view"]
                v.cam.lookat[:] = [x, 0.0, z]
                v.cam.distance, v.cam.azimuth, v.cam.elevation = dist, az, el
                state["view"] = None
            if not state["paused"]:
                for _ in range(10):
                    mujoco.mj_step(model, data)
            v.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()

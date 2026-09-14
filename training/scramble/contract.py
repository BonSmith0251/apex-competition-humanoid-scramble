"""Single source of truth: constants imported from the Box Scramble competition repo itself.

Anything the referee defines is imported, never copied, so the training env cannot drift from the
scoring env. The competition checkout lives at COMP_REPO (override with SCRAMBLE_REPO).
"""

from __future__ import annotations

import pathlib
import sys

COMP_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(COMP_REPO) not in sys.path:
    sys.path.insert(0, str(COMP_REPO))

from env import course as ref_course  # noqa: E402
from env import sim as ref_sim  # noqa: E402

# Physics / control
PHYS_DT = ref_sim.PHYS_DT
FRAME_SKIP = ref_sim.FRAME_SKIP
CTRL_DT = PHYS_DT * FRAME_SKIP
ACTION_SCALE = ref_sim.ACTION_SCALE
ACT_DIM = ref_sim.ACT_DIM                # 22
N_LEG_DOF = ref_sim.N_LEG_DOF            # 12
STATE_DIM = ref_sim.STATE_DIM            # 256
OBS_DIM = ref_sim.OBS_DIM                # 136
KP = ref_sim.KP
KD = ref_sim.KD
DEFAULT_ANGLES = ref_sim.DEFAULT_ANGLES
GAIT_PERIOD = ref_sim.GAIT_PERIOD
AIR_DENSITY = ref_sim.AIR_DENSITY
WIND_MAX_MS = ref_sim.WIND_MAX_MS
RESET_NOISE = ref_sim.RESET_NOISE
FALL_CLEARANCE = ref_sim.FALL_CLEARANCE
UPRIGHT_MIN = ref_sim.UPRIGHT_MIN
QVEL_GLITCH_LIMIT = ref_sim.QVEL_GLITCH_LIMIT
START_X = ref_sim.START_X
FINISH_HEIGHT_TOL = ref_sim.FINISH_HEIGHT_TOL
DEFAULT_MAX_STEPS = ref_sim.DEFAULT_MAX_STEPS

# Perception geometry
SCAN_X = ref_sim.SCAN_X
SCAN_Y = ref_sim.SCAN_Y
OVERHEAD_X = ref_sim.OVERHEAD_X
SCAN_CLIP = ref_sim.SCAN_CLIP
RAY_FROM_ABOVE = ref_sim.RAY_FROM_ABOVE
HAND_RAY_RANGE = ref_sim.HAND_RAY_RANGE

# Room
PLINTH_TOP = ref_course.PLINTH_TOP
TRACK_HALF_W = ref_course.TRACK_HALF_W
ROOM_LENGTH = ref_course.ROOM_LENGTH
FINISH_RISE = ref_course.FINISH_RISE
APRON_LEN = ref_course.APRON_LEN
FIELD_LEN = ref_course.FIELD_LEN
GEOM_PREFIX = ref_course.GEOM_PREFIX
WORLD_GROUP = ref_course.WORLD_GROUP

build_floor = ref_course.build_floor
floor_xml_fragment = ref_course.floor_xml_fragment
scene_xml = ref_sim._scene_xml
mesh_assets = ref_sim._mesh_assets


def start_plinth_box() -> tuple[float, float, float, float, float, float]:
    """The unnamed start plinth sim._scene_xml adds (cx, cy, cz, hx, hy, hz)."""
    return (START_X - 0.7, 0.0, PLINTH_TOP - 0.2, 1.5, TRACK_HALF_W, 0.2)


def static_boxes() -> list[tuple[float, float, float, float, float, float]]:
    """Every ray-visible static box in the empty room: start plinth + floor slabs + platform."""
    out = [start_plinth_box()]
    for seg in build_floor():
        for cx, cy, cz, hx, hy, hz, _ in seg.boxes:
            out.append((cx, cy, cz, hx, hy, hz))
    return out


def empty_room_xml() -> str:
    """The referee's scene with no box field: robot + floor plane + start plinth + floor slabs."""
    return scene_xml(floor_xml_fragment(build_floor()), "")

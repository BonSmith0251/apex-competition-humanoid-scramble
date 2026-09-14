"""Practice scenes for the two curricula queued after walking."""
from dataclasses import asdict, dataclass
import math

from training.scramble import contract as C


@dataclass(frozen=True)
class ContactStage:
    name: str
    count: int
    height: float
    side: float
    density: float
    goal_x: float
    seconds: float
    wind: float
    pass_rate: float
    push_distance: float = 0
    contact_steps: int = 0
    interaction_only: bool = False
    box_x: float = 1.2
    spawn_jitter: float = 0.12


NAVIGATION = (
    ContactStage("sparse_low_boxes", 3, 0.22, 0.40, 100, 9, 18, 1, 0.80),
    ContactStage("mixed_footing", 6, 0.35, 0.55, 180, 12, 24, 3, 0.80),
    ContactStage("dense_navigation", 9, 0.50, 0.65, 280, 12, 26, 5, 0.80),
)
PUSHING = (
    ContactStage("reach_and_contact", 1, 0.85, 0.60, 20, 3.0, 8, 0, 0.80,
                 0, 3, interaction_only=True, box_x=0.0, spawn_jitter=0.06),
    ContactStage("contact_and_brace", 1, 0.70, 0.60, 30, 3.0, 10, 0, 0.80,
                 0.03, 3, interaction_only=True, box_x=0.20, spawn_jitter=0.08),
    ContactStage("low_box_push", 1, 0.42, 0.60, 40, 3.0, 14, 0, 0.80,
                 0.10, 3, interaction_only=True, box_x=0.35),
    ContactStage("push_and_pass", 1, 0.42, 0.70, 85, 5.0, 18, 2, 0.80, 0.25, 5),
    ContactStage("arm_supported_passage", 4, 0.42, 0.75, 130, 7.0, 22, 4, 0.80, 0.30, 8),
)
CURRICULA = {"obstacle_navigation": NAVIGATION, "pushing_arm_support": PUSHING}

PUSH_REWARD = dict(version=2, potential_weight=8.0, potential_decay=4.0,
                   gamma=0.99, contact_step=2.0, contact_milestone=8.0,
                   push_per_meter=80.0, onward_per_meter=4.0,
                   time_cost=0.01, timeout_penalty=5.0,
                   success_bonus=30.0, failure_penalty=20.0)


def reward_settings(family):
    return dict(PUSH_REWARD) if family == "pushing_arm_support" else {"version": 1}


def settings(family):
    return [asdict(s) for s in CURRICULA[family]]


def boxes_for(stage, pushing):
    """Separated grid cells permit position/yaw jitter without spawn overlap."""
    boxes = []
    for i in range(stage.count):
        if pushing:
            x, y = (stage.box_x, 0.0) if i == 0 else (3.0 + (i - 1) * 1.2, (-1) ** i * 1.2)
        else:
            x, y = 2.0 + 2.7 * (i // 3), (i % 3 - 1) * 1.6
        scale = 1.0 if pushing or i % 2 == 0 else 0.75
        boxes.append(dict(x=x, y=y, half=stage.side * scale / 2,
                          half_height=stage.height * scale / 2,
                          density=stage.density * (1 if i % 2 == 0 else 0.8)))
    return boxes


def scene(stage, pushing):
    body_xml = []
    for i, b in enumerate(boxes_for(stage, pushing)):
        low, high = C.ref_course._friction_band(b["density"])
        body_xml.append(
            f'<body name="box_{i}" pos="{b["x"]} {b["y"]} {C.PLINTH_TOP + b["half_height"]}">'
            f'<freejoint name="box_joint_{i}"/>'
            f'<geom name="box_{i}_geom" type="box" size="{b["half"]} {b["half"]} {b["half_height"]}" '
            f'density="{b["density"]}" condim="3" group="{C.WORLD_GROUP}" '
            f'friction="{(low + high) / 2} .1 .1" rgba=".35 .70 .95 1"/>'
            '</body>')
    xml = C.scene_xml(C.floor_xml_fragment(C.build_floor()), "\n".join(body_xml))
    # Training reward sensors only: no additional actor observation channels.
    sensors = []
    for limb in ("left_wrist_roll_link", "right_wrist_roll_link", "left_elbow_link", "right_elbow_link"):
        sensors.append(f'<contact name="support_{limb}" body1="{limb}" body2="box_0" '
                       'data="force" reduce="netforce"/>')
    return xml.replace("</mujoco>", '<sensor>' + ''.join(sensors) + '</sensor></mujoco>')

"""Walking curriculum; all thresholds are experiment targets, not proven capability."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    seconds: float
    speed: float
    wind: float
    friction: tuple[float, float]
    yaw_reset: float
    lateral_reset: float
    push_dv: float
    min_distance: float
    max_speed_rmse: float
    max_lateral: float
    pass_rate: float


STAGES = (
    Stage("standing_balance", 5, 0.0, 0, (0.9, 0.9), 0.03, 0.02, 0, 0, 0.20, 0.35, 0.90),
    Stage("slow_walk", 10, 0.5, 1, (0.85, 1.0), 0.08, 0.05, 0, 3.0, 0.30, 0.60, 0.85),
    Stage("steady_walk", 14, 0.8, 3, (0.75, 1.05), 0.18, 0.15, 0, 8.0, 0.40, 0.75, 0.85),
    Stage("push_recovery", 16, 1.0, 6, (0.65, 1.1), 0.25, 0.25, 0.35, 11.0, 0.45, 0.90, 0.80),
)


def as_config():
    return [asdict(stage) for stage in STAGES]


def promote(stage: int, consecutive_passes: int, success_rate: float):
    consecutive_passes = consecutive_passes + 1 if success_rate >= STAGES[stage].pass_rate else 0
    if consecutive_passes >= 2 and stage < len(STAGES) - 1:
        return stage + 1, 0
    return stage, consecutive_passes

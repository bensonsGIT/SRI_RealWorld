from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class VehicleTrack:
    track_id: int
    speeds_ms: List[float] = field(default_factory=list)
    headings_rad: List[float] = field(default_factory=list)
    x_positions: List[float] = field(default_factory=list)
    y_positions: List[float] = field(default_factory=list)


@dataclass
class SceneStats:
    scene_id: str
    mean_speed_ms: float
    std_speed_ms: float
    mean_following_dist_m: float
    lane_change_rate: float  # lane changes per second
    tracks: List[VehicleTrack] = field(default_factory=list)


class BaseDatasetLoader(ABC):
    def __init__(self, data_root: str):
        self.data_root = data_root

    @abstractmethod
    def load_scenes(self) -> List[SceneStats]:
        ...

    @abstractmethod
    def num_scenes(self) -> int:
        ...

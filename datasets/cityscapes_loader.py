"""
Cityscapes loader — extracts scene-level semantic context (urban density,
lane count, pedestrian presence) to contextualize reward calibration.

Cityscapes provides pixel-level semantic segmentation but not vehicle tracks,
so this loader focuses on scene type classification rather than trajectory stats.

Data layout:
    <data_root>/
        gtFine/train/<city>/<city>_<seq>_<frame>_gtFine_labelIds.png
        leftImg8bit/train/<city>/<city>_<seq>_<frame>_leftImg8bit.png

Download: https://www.cityscapes-dataset.com/
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base_loader import BaseDatasetLoader, SceneStats

_VEHICLE_IDS = {26, 27, 28}   # car, motorcycle, bicycle
_ROAD_ID = 7


@dataclass
class CityscapesScene:
    city: str
    sequence: str
    frame: str
    label_path: str
    image_path: str
    vehicle_pixel_ratio: float = 0.0
    road_pixel_ratio: float = 0.0
    estimated_lane_count: int = 0


class CityscapesLoader(BaseDatasetLoader):
    """
    Loads Cityscapes scenes and extracts high-level scene type metadata.
    Use this to bucket reward calibration targets by urban density.
    """

    def __init__(self, data_root: str, split: str = "train"):
        super().__init__(data_root)
        self.split = split
        self._scenes: Optional[List[CityscapesScene]] = None

    def _discover_scenes(self) -> List[CityscapesScene]:
        scenes = []
        label_root = Path(self.data_root) / "gtFine" / self.split
        img_root = Path(self.data_root) / "leftImg8bit" / self.split
        if not label_root.exists():
            raise FileNotFoundError(f"Cityscapes gtFine not found at {label_root}")
        for city_dir in sorted(label_root.iterdir()):
            if not city_dir.is_dir():
                continue
            for label_file in sorted(city_dir.glob("*_gtFine_labelIds.png")):
                parts = label_file.stem.split("_")
                city, seq, frame = parts[0], parts[1], parts[2]
                img_file = img_root / city / f"{city}_{seq}_{frame}_leftImg8bit.png"
                scenes.append(CityscapesScene(
                    city=city, sequence=seq, frame=frame,
                    label_path=str(label_file), image_path=str(img_file),
                ))
        return scenes

    def _analyze_label_image(self, scene: CityscapesScene) -> CityscapesScene:
        try:
            from PIL import Image
            label_img = np.array(Image.open(scene.label_path))
            total = label_img.size
            scene.vehicle_pixel_ratio = sum(np.sum(label_img == v) for v in _VEHICLE_IDS) / total
            road_pixels = np.sum(label_img == _ROAD_ID)
            scene.road_pixel_ratio = road_pixels / total
            h, _ = label_img.shape
            scene.estimated_lane_count = max(1, round((road_pixels / max(h, 1)) / 150))
        except Exception:
            pass
        return scene

    def load_scenes(self) -> List[SceneStats]:
        if self._scenes is None:
            self._scenes = self._discover_scenes()
        results = []
        for scene in self._scenes:
            self._analyze_label_image(scene)
            results.append(SceneStats(
                scene_id=f"{scene.city}_{scene.sequence}_{scene.frame}",
                mean_speed_ms=0.0, std_speed_ms=0.0,
                mean_following_dist_m=0.0, lane_change_rate=0.0,
            ))
        return results

    def num_scenes(self) -> int:
        if self._scenes is None:
            self._scenes = self._discover_scenes()
        return len(self._scenes)

    def scene_density_buckets(self) -> dict:
        """Classify scenes into low/medium/high vehicle density buckets."""
        if self._scenes is None:
            self._scenes = self._discover_scenes()
        for s in self._scenes:
            self._analyze_label_image(s)
        buckets: dict = {"low": 0, "medium": 0, "high": 0}
        for s in self._scenes:
            r = s.vehicle_pixel_ratio
            if r < 0.03:
                buckets["low"] += 1
            elif r < 0.08:
                buckets["medium"] += 1
            else:
                buckets["high"] += 1
        return buckets

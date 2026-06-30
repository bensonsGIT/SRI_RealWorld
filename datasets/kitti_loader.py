"""
KITTI tracking dataset loader.
Extracts per-vehicle speed and following-distance statistics from annotated
3D bounding box tracks — the same quantities the reward function optimizes.

Data layout:
    <data_root>/tracking/training/label_02/<sequence>.txt

Download: http://www.cvlibs.net/datasets/kitti/eval_tracking.php

Label format per line:
    frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry
"""
from pathlib import Path
from typing import Dict, List

import numpy as np

from .base_loader import BaseDatasetLoader, SceneStats, VehicleTrack

_FPS = 10.0
_VEHICLE_TYPES = {"Car", "Van", "Truck"}


class KITTILoader(BaseDatasetLoader):
    """
    Parses KITTI tracking annotations to extract real-world behavioral stats:
    - Speed distributions (m/s)
    - Following distances (m)
    - Lane change rates (approximated via lateral displacement)
    """

    def __init__(self, data_root: str, split: str = "training"):
        super().__init__(data_root)
        self.label_dir = Path(data_root) / "tracking" / split / "label_02"

    def _parse_sequence(self, label_file: Path) -> List[VehicleTrack]:
        tracks: Dict[int, VehicleTrack] = {}
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 17 or parts[2] not in _VEHICLE_TYPES:
                    continue
                track_id = int(parts[1])
                z = float(parts[15])   # forward (depth) in KITTI camera coords
                x = float(parts[13])   # lateral
                if track_id not in tracks:
                    tracks[track_id] = VehicleTrack(track_id=track_id)
                tracks[track_id].x_positions.append(z)
                tracks[track_id].y_positions.append(x)
        for track in tracks.values():
            xs = track.x_positions
            if len(xs) >= 2:
                track.speeds_ms = [abs(xs[i+1] - xs[i]) * _FPS for i in range(len(xs)-1)]
        return list(tracks.values())

    def _scene_stats(self, seq_id: str, tracks: List[VehicleTrack]) -> SceneStats:
        all_speeds = [s for t in tracks for s in t.speeds_ms]
        mean_speed = float(np.mean(all_speeds)) if all_speeds else 0.0
        std_speed = float(np.std(all_speeds)) if all_speeds else 0.0

        following_dists = []
        max_frames = max((len(t.x_positions) for t in tracks), default=0)
        for frame in range(max_frames):
            positions = sorted(
                t.x_positions[frame] for t in tracks if frame < len(t.x_positions)
            )
            for i in range(len(positions) - 1):
                gap = positions[i+1] - positions[i]
                if 0 < gap < 100:
                    following_dists.append(gap)

        lc_events, total_frames = 0, 0
        for track in tracks:
            ys = track.y_positions
            lc_events += sum(1 for i in range(len(ys)-1) if abs(ys[i+1] - ys[i]) > 1.5)
            total_frames += max(len(ys) - 1, 0)

        return SceneStats(
            scene_id=seq_id,
            mean_speed_ms=round(mean_speed, 3),
            std_speed_ms=round(std_speed, 3),
            mean_following_dist_m=round(float(np.mean(following_dists)) if following_dists else 0.0, 2),
            lane_change_rate=round(lc_events / (total_frames / _FPS) if total_frames > 0 else 0.0, 4),
            tracks=tracks,
        )

    def load_scenes(self) -> List[SceneStats]:
        if not self.label_dir.exists():
            raise FileNotFoundError(f"KITTI label dir not found: {self.label_dir}")
        scenes = []
        for label_file in sorted(self.label_dir.glob("*.txt")):
            tracks = self._parse_sequence(label_file)
            if tracks:
                scenes.append(self._scene_stats(label_file.stem, tracks))
        return scenes

    def num_scenes(self) -> int:
        return len(list(self.label_dir.glob("*.txt"))) if self.label_dir.exists() else 0

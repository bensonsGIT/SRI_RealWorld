"""
NuScenes loader — extracts highway-relevant behavioral statistics using
the official nuscenes-devkit.

Requires: pip install nuscenes-devkit

Data layout:
    <data_root>/v1.0-mini/  (or v1.0-trainval)

Download: https://www.nuscenes.org/nuscenes

Only scenes where average ego speed > min_speed_ms are included
to keep results relevant to the highway-env domain.
"""
from typing import List, Optional

import numpy as np

from .base_loader import BaseDatasetLoader, SceneStats, VehicleTrack

_MIN_HIGHWAY_SPEED_MS = 10.0
_VEHICLE_CATEGORIES = {
    "vehicle.car", "vehicle.truck",
    "vehicle.bus.bendy", "vehicle.bus.rigid",
}


class NuScenesLoader(BaseDatasetLoader):
    """
    Extracts speed, following distance, and lane-change statistics from
    nuScenes annotations. Filters to highway-speed scenes by default.
    """

    def __init__(self, data_root: str, version: str = "v1.0-mini",
                 min_speed_ms: float = _MIN_HIGHWAY_SPEED_MS):
        super().__init__(data_root)
        self.version = version
        self.min_speed_ms = min_speed_ms
        self._nusc = None

    def _get_nusc(self):
        if self._nusc is None:
            try:
                from nuscenes.nuscenes import NuScenes
            except ImportError:
                raise ImportError("nuscenes-devkit required: pip install nuscenes-devkit")
            self._nusc = NuScenes(version=self.version, dataroot=self.data_root, verbose=False)
        return self._nusc

    def _load_scene(self, scene_record: dict) -> Optional[SceneStats]:
        nusc = self._get_nusc()
        sample_token = scene_record["first_sample_token"]
        ego_speeds: List[float] = []
        track_positions: dict = {}
        prev_ego_pose, prev_ts = None, None

        while sample_token:
            sample = nusc.get("sample", sample_token)
            ego_pose = nusc.get("ego_pose",
                nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"])
            ts = ego_pose["timestamp"] / 1e6
            ex, ey = ego_pose["translation"][0], ego_pose["translation"][1]

            if prev_ego_pose is not None and prev_ts is not None:
                dt = ts - prev_ts
                if dt > 0:
                    dx, dy = ex - prev_ego_pose[0], ey - prev_ego_pose[1]
                    ego_speeds.append((dx**2 + dy**2) ** 0.5 / dt)

            prev_ego_pose, prev_ts = (ex, ey), ts

            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                if not any(ann["category_name"].startswith(c) for c in _VEHICLE_CATEGORIES):
                    continue
                inst = ann["instance_token"]
                x, y = ann["translation"][0], ann["translation"][1]
                track_positions.setdefault(inst, []).append((x, y, ts))

            sample_token = sample["next"]

        mean_ego_speed = float(np.mean(ego_speeds)) if ego_speeds else 0.0
        if mean_ego_speed < self.min_speed_ms:
            return None

        tracks: List[VehicleTrack] = []
        for i, (inst, positions) in enumerate(track_positions.items()):
            if len(positions) < 2:
                continue
            track = VehicleTrack(track_id=i)
            for j in range(len(positions) - 1):
                x0, y0, t0 = positions[j]
                x1, y1, t1 = positions[j+1]
                dt = t1 - t0
                if dt > 0:
                    track.speeds_ms.append(((x1-x0)**2 + (y1-y0)**2) ** 0.5 / dt)
                track.x_positions.append(x0)
                track.y_positions.append(y0)
            tracks.append(track)

        following_dists = []
        max_len = max((len(t.x_positions) for t in tracks), default=0)
        for fi in range(max_len):
            xs = sorted(t.x_positions[fi] for t in tracks if fi < len(t.x_positions))
            for k in range(len(xs) - 1):
                gap = xs[k+1] - xs[k]
                if 0 < gap < 100:
                    following_dists.append(gap)

        lc_events, total_steps = 0, 0
        for track in tracks:
            ys = track.y_positions
            lc_events += sum(1 for k in range(len(ys)-1) if abs(ys[k+1] - ys[k]) > 2.0)
            total_steps += max(len(ys) - 1, 0)

        all_speeds = [s for t in tracks for s in t.speeds_ms]
        return SceneStats(
            scene_id=scene_record["token"],
            mean_speed_ms=round(float(np.mean(all_speeds)) if all_speeds else mean_ego_speed, 3),
            std_speed_ms=round(float(np.std(all_speeds)) if all_speeds else 0.0, 3),
            mean_following_dist_m=round(float(np.mean(following_dists)) if following_dists else 0.0, 2),
            lane_change_rate=round(lc_events / total_steps if total_steps > 0 else 0.0, 4),
            tracks=tracks,
        )

    def load_scenes(self) -> List[SceneStats]:
        nusc = self._get_nusc()
        return [s for scene in nusc.scene for s in [self._load_scene(scene)] if s is not None]

    def num_scenes(self) -> int:
        return len(self._get_nusc().scene)

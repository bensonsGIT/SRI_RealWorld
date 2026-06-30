"""
Extracts aggregated behavioral statistics from a real-world dataset
and saves them to JSON for use by reward_calibrator.py.

Usage:
    python -m datasets.behavioral_stats --dataset kitti --data-root /path/to/kitti
    python -m datasets.behavioral_stats --dataset nuscenes --data-root /path/to/nuscenes
    python -m datasets.behavioral_stats --dataset cityscapes --data-root /path/to/cityscapes
"""
import argparse
import json
import os
from typing import List

import numpy as np

from .base_loader import SceneStats


def aggregate_stats(scenes: List[SceneStats]) -> dict:
    """Aggregate per-scene stats into dataset-level distributions."""
    speeds = [s.mean_speed_ms for s in scenes if s.mean_speed_ms > 0]
    following = [s.mean_following_dist_m for s in scenes if s.mean_following_dist_m > 0]
    lc_rates = [s.lane_change_rate for s in scenes]
    all_vehicle_speeds = [sp for scene in scenes for track in scene.tracks for sp in track.speeds_ms]

    def _stats(vals):
        if not vals:
            return {"mean": 0, "std": 0, "p5": 0, "p50": 0, "p95": 0}
        return {
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals)), 3),
            "p5": round(float(np.percentile(vals, 5)), 3),
            "p50": round(float(np.percentile(vals, 50)), 3),
            "p95": round(float(np.percentile(vals, 95)), 3),
        }

    scene_speed = _stats(speeds)
    scene_speed["mean_kmh"] = round(scene_speed["mean"] * 3.6, 1)
    veh_speed = _stats(all_vehicle_speeds)
    veh_speed["mean_kmh"] = round(veh_speed["mean"] * 3.6, 1)
    follow_stats = _stats(following)
    follow_stats["p10"] = round(float(np.percentile(following, 10)), 2) if following else 0

    return {
        "num_scenes": len(scenes),
        "num_tracks": sum(len(s.tracks) for s in scenes),
        "speed_ms": scene_speed,
        "vehicle_speed_ms": veh_speed,
        "following_dist_m": follow_stats,
        "lane_change_rate_per_s": {
            "mean": round(float(np.mean(lc_rates)), 5) if lc_rates else 0,
            "std": round(float(np.std(lc_rates)), 5) if lc_rates else 0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["kitti", "nuscenes", "cityscapes"], required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--version", default="v1.0-mini", help="NuScenes version string")
    parser.add_argument("--out", default="results/realworld_stats.json")
    args = parser.parse_args()

    if args.dataset == "kitti":
        from .kitti_loader import KITTILoader
        loader = KITTILoader(args.data_root)
    elif args.dataset == "nuscenes":
        from .nuscenes_loader import NuScenesLoader
        loader = NuScenesLoader(args.data_root, version=args.version)
    else:
        from .cityscapes_loader import CityscapesLoader
        loader = CityscapesLoader(args.data_root)

    print(f"Loading {args.dataset} ({loader.num_scenes()} scenes)...")
    scenes = loader.load_scenes()
    print(f"Loaded {len(scenes)} usable scenes.")

    stats = aggregate_stats(scenes)
    stats["dataset"] = args.dataset
    stats["data_root"] = args.data_root

    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved to {args.out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

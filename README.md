# Autonomous Driving Reward Optimization — SRI Real World

McNair Research Project — Cleveland State University

Extends the [autonomous-driving-research](https://github.com/bensonsgit/autonomous-driving-research) simulation work with **real-world dataset integration** (Cityscapes, KITTI, NuScenes) to calibrate reward functions against observed human driving behavior.

## Research Question

Can an LLM-based agent iteratively improve autonomous driving behavior through agentic reward function optimization, validated against real-world driving statistics?

## Stack

- **Simulator:** highway-env (Gymnasium)
- **RL:** PPO via stable-baselines3
- **Agent:** mini-swe-agent (Claude Sonnet)
- **Logging:** TensorBoard
- **Datasets:** Cityscapes, KITTI, NuScenes

## Usage

```bash
# Train and evaluate
python train.py

# Watch the agent drive
python evaluate.py

# Run optimization loop (N iterations)
bash optimize_loop.sh 1 10

# Extract real-world behavioral statistics for reward calibration
python -m datasets.behavioral_stats --dataset kitti --data-root /path/to/kitti
python -m datasets.behavioral_stats --dataset nuscenes --data-root /path/to/nuscenes

# Recommend reward parameters from real-world stats
python -m datasets.reward_calibrator --stats results/realworld_stats.json

# Patch rewards/reward_fn.py with the recommended constants
python -m datasets.reward_calibrator --stats results/realworld_stats.json --apply
```

## Structure

- `rewards/baseline.py` — original reward function, never modified
- `rewards/reward_fn.py` — current reward, modified each iteration
- `experiments/` — archived reward versions and metrics per iteration
- `results/` — latest run output
- `datasets/` — real-world dataset loaders and behavioral analysis
  - `datasets/base_loader.py` — `VehicleTrack` / `SceneStats` dataclasses + `BaseDatasetLoader` ABC
  - `datasets/cityscapes_loader.py` — scene density / lane count from Cityscapes segmentation masks
  - `datasets/kitti_loader.py` — speed & following-distance from KITTI tracking annotations
  - `datasets/nuscenes_loader.py` — speed, following-distance & lane-change rate from nuScenes
  - `datasets/behavioral_stats.py` — aggregates per-dataset stats → `results/realworld_stats.json`
  - `datasets/reward_calibrator.py` — reads stats, recommends reward constants, optionally patches `reward_fn.py`

## Dataset Setup

### KITTI
Download the **tracking** split from [cvlibs.net/datasets/kitti](http://www.cvlibs.net/datasets/kitti/eval_tracking.php).
Expected path: `datasets/data/kitti/tracking/training/label_02/`

### NuScenes
Download from [nuscenes.org](https://www.nuscenes.org/nuscenes) (`v1.0-mini` works for testing).
Expected path: `datasets/data/nuscenes/v1.0-mini/`
Requires: `pip install nuscenes-devkit`

### Cityscapes
Download from [cityscapes-dataset.com](https://www.cityscapes-dataset.com/).
Expected paths: `datasets/data/cityscapes/gtFine/` and `datasets/data/cityscapes/leftImg8bit/`

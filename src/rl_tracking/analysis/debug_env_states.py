"""
Utility script to exercise the straight-line tracking environment without running the full RL loop.

The goal is to understand why we still observe so many empty observations (states of length 1)
entering the replay buffer during training.  We iterate through a handful of events, repeatedly
resetting the environment, stepping greedily (preferring truth hits when available), and logging
statistics about where the pipeline fails to provide valid candidates.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from torch.utils.data import DataLoader

from rl_tracking.environment.tracking_env import StraightLineTrackingEnv
from rl_tracking.preprocessing.hit_candidates import EventProcessor
from rl_tracking.utils.config_loader import load_config
from rl_tracking.utils.logger import get_logger
from rl_tracking.utils.data_paths import resolve_data_directories
from rl_tracking.utils.stream_loading import TrackingDataModule


logger = get_logger(__name__)


def build_data_module(config_path: Path) -> tuple[TrackingDataModule, dict]:
    """Instantiate the data module and return it together with the raw configuration dict."""
    config = load_config(config_path)
    data_cfg = config["data"]

    base_dir, file_paths = resolve_data_directories(
        data_cfg,
        default_dir=Path(data_cfg["base_dir"]),
    )
    if not file_paths:
        raise FileNotFoundError(
            f"No TrackML parts found with current configuration (base_dir={base_dir})."
        )

    ep_cfg = data_cfg.get("event_processor", {})
    event_processor = EventProcessor(base_dir, ep_cfg.get("n_neighbors", 20))

    dm = TrackingDataModule(
        file_paths=[str(p) for p in file_paths],
        batch_size=data_cfg.get("batch_size", 128),
        event_processor=event_processor,
        num_workers=data_cfg.get("num_workers", 0),
        val_split=data_cfg.get("val_split", 0.2),
        test_split=data_cfg.get("test_split", 0.1),
        random_seed=data_cfg.get("random_seed", 42),
    )
    dm.setup(stage="fit")
    return dm, config


def choose_action(env: StraightLineTrackingEnv, info: dict) -> Optional[int]:
    """Pick an action for debugging purposes.

    Preference order:
    1. If truth candidates exist, pick the first truth hit index.
    2. Otherwise, select the highest-ranked candidate (index 0).
    3. If there are no candidates, return ``None``.
    """
    candidates = env.current_candidates
    if candidates is None or candidates.empty:
        return None

    truth_ids = env.current_truth_hit_ids or set()
    candidate_hit_ids = info.get("candidate_hit_ids", [])
    if truth_ids:
        for idx, hit_id in enumerate(candidate_hit_ids):
            if hit_id in truth_ids:
                return idx

    return 0


def debug_environment(env: StraightLineTrackingEnv, episodes: int, max_steps: int) -> Counter:
    """Run several episodes through the environment and print diagnostics."""
    stats = Counter()
    step_lengths: list[int] = []
    termination_reasons: Counter[str] = Counter()
    candidate_counts: list[int] = []
    truth_candidate_counts: list[int] = []
    no_candidate_examples: list[dict] = []

    for episode_idx in range(episodes):
        state, info = env.reset()

        if state is None:
            stats["reset_failed"] += 1
            continue

        stats["episodes_started"] += 1
        steps = 0

        while steps < max_steps:
            if env.current_candidates is not None:
                candidate_counts.append(len(env.current_candidates))
            if env.current_truth_hit_ids:
                truth_candidate_counts.append(len(env.current_truth_hit_ids))

            action = choose_action(env, info)
            if action is None:
                stats["no_candidates"] += 1
                if len(no_candidate_examples) < 10:
                    layer_hits_full = env.all_hits[
                        (env.all_hits["unique_layer_id"] == env.current_target_unique_layer)
                        & (env.all_hits["volume_id"] == env.current_target_volume)
                        & (env.all_hits["layer_id"] == env.current_target_layer_raw)
                    ]
                    truth_hits_layer = env.truth_hits[
                        env.truth_hits["unique_layer_id"] == env.current_target_unique_layer
                    ]
                    predicted_point = (
                        env.current_predicted_point.tolist()
                        if env.current_predicted_point is not None
                        else [None, None, None]
                    )
                    truth_point = (
                        truth_hits_layer[["x", "y", "z"]].iloc[0].tolist()
                        if not truth_hits_layer.empty
                        else [None, None, None]
                    )
                    distance = None
                    if env.current_predicted_point is not None and not truth_hits_layer.empty:
                        diff = env.current_predicted_point - truth_hits_layer[["x", "y", "z"]].iloc[0].to_numpy()
                        distance = float(np.linalg.norm(diff))
                    no_candidate_examples.append(
                        {
                            "episode": episode_idx,
                            "step": steps,
                            "target_layer": env.current_target_unique_layer,
                            "target_volume": env.current_target_volume,
                            "truth_remaining": env.current_remaining_hits,
                            "truth_hit_ids": list(env.current_truth_hit_ids),
                            "candidate_count": 0,
                            "layer_hits_available": int(len(layer_hits_full)),
                            "predicted_point": predicted_point,
                            "truth_point": truth_point,
                            "distance_to_truth": distance,
                        }
                    )
                break

            next_state, reward, done, _, info = env.step(action)
            steps += 1

            if next_state is None:
                stats["None_next_state"] += 1
                break

            if done:
                last_stats = getattr(env, "last_episode_stats", {}) or {}
                reason = last_stats.get("reason", "unknown")
                termination_reasons[reason] += 1
                stats["episodes_finished"] += 1
                break

        step_lengths.append(steps)

    total = max(1, stats["episodes_started"])
    print("=== Environment debug summary ===")
    print(f"Episodes attempted: {episodes}")
    print(f"Episodes started:   {stats['episodes_started']}")
    print(f"Episodes finished:  {stats['episodes_finished']}")
    print(f"Resets failed:      {stats['reset_failed']}")
    print(f"Steps with no candidates: {stats['no_candidates']}")
    print(f"Transitions with None next_state: {stats['None_next_state']}")
    if step_lengths:
        print(
            "Average steps per episode: "
            f"{np.mean(step_lengths):.2f} (median={np.median(step_lengths):.1f}, max={max(step_lengths)})"
        )
    if termination_reasons:
        print("Termination reasons:")
        for reason, count in termination_reasons.most_common():
            print(f"  - {reason}: {count}")
    if candidate_counts:
        print(
            "Candidate count per step: "
            f"mean={np.mean(candidate_counts):.2f}, median={np.median(candidate_counts):.1f}, "
            f"min={min(candidate_counts)}, max={max(candidate_counts)}"
        )
    if truth_candidate_counts:
        print(
            "Truth candidate count per step: "
            f"mean={np.mean(truth_candidate_counts):.2f}, median={np.median(truth_candidate_counts):.1f}, "
            f"min={min(truth_candidate_counts)}, max={max(truth_candidate_counts)}"
        )
    if no_candidate_examples:
        print("Sample situations with no candidates:")
        for example in no_candidate_examples:
            print(
                f"  Episode {example['episode']} step {example['step']} -> "
                f"layer {example['target_layer']} (volume {example['target_volume']}), "
                f"truth_remaining={example['truth_remaining']}, "
                f"truth_hits={example['truth_hit_ids']}, "
                f"layer_hits_available={example['layer_hits_available']}, "
                f"distance_to_truth={example['distance_to_truth']}"
            )
    return stats


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Debug straight-line tracking environment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/rl_tracking/config/train_config.yaml"),
        help="Path to the training configuration YAML.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="Number of environment episodes to simulate.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=256,
        help="Maximum number of steps per episode.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    dm, config = build_data_module(args.config)
    train_loader = DataLoader(
        dm.train_dataset,
        batch_size=1,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    env_cfg = config["environment"]
    env = StraightLineTrackingEnv(
        train_loader,
        particle_filters=env_cfg.get("particle_filters"),
        hit_filters=env_cfg.get("hit_filters"),
        use_distance_reward=env_cfg.get("use_distance_reward", False),
        deterministic=True,
        max_candidates=env_cfg.get("max_candidates", 20),
        candidate_distance_max=env_cfg.get("candidate_distance_max", 100.0),
        max_track_abs_eta=env_cfg.get("max_track_abs_eta"),
        max_track_vertex_radius=env_cfg.get("max_track_vertex_radius"),
        max_track_vertex_abs_z=env_cfg.get("max_track_vertex_abs_z"),
        min_track_truth_hits=env_cfg.get("min_track_truth_hits"),
        max_track_truth_hits=env_cfg.get("max_track_truth_hits"),
    )

    print(
        f"Initialized environment with seed length={env.SEED_LENGTH}, "
        f"max_candidates={env.max_candidates}, "
        f"candidate_distance_max={env.candidate_distance_max}, "
        f"max_track_abs_eta={env.max_track_abs_eta}, "
        f"max_track_vertex_radius={env.max_track_vertex_radius}, "
        f"max_track_vertex_abs_z={env.max_track_vertex_abs_z}, "
        f"min_track_truth_hits={env.min_track_truth_hits}, "
        f"max_track_truth_hits={env.max_track_truth_hits}."
    )
    debug_environment(env, episodes=args.episodes, max_steps=args.max_steps)


if __name__ == "__main__":
    main()


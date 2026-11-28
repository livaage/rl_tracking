from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

import numpy as np
from trackml.dataset import load_event

from rl_tracking.analysis.straight_line_propagation_metrics import (
    collect_event_prefixes,
)
from rl_tracking.environment import StraightLineBatchEnv
from rl_tracking.utils.config_loader import load_config
from rl_tracking.utils.data_paths import resolve_data_directories


def _load_events(prefixes: Sequence[Path]) -> Iterator[tuple]:
    for prefix in prefixes:
        yield load_event(prefix)


def _summarise_episode(event_name: str, rewards: List[float], layer_accuracies: List[float]) -> None:
    total_reward = float(np.sum(rewards)) if rewards else 0.0
    mean_accuracy = float(np.mean(layer_accuracies)) if layer_accuracies else 0.0
    print(f"Event {event_name}: total_reward={total_reward:.3f}, mean_accuracy={mean_accuracy:.3f}")


def run_straight_line_env(config_path: Path) -> None:
    config = load_config(config_path)
    data_cfg = config.get("data", {})
    env_cfg = config.get("environment", {})

    base_dir, data_dirs = resolve_data_directories(data_cfg, default_dir=None)
    if base_dir is None:
        base_dir = Path(data_cfg.get("base_dir", "."))

    max_events = data_cfg.get("max_events", None)
    if max_events is not None and max_events <= 0:
        raise ValueError("max_events must be positive when provided.")

    prefixes: List[Path] = []
    for directory in data_dirs:
        event_prefixes = collect_event_prefixes(Path(directory), limit=None)
        prefixes.extend(event_prefixes)

    if not prefixes:
        raise RuntimeError(f"No TrackML events found in directories: {data_dirs}")

    if max_events is not None:
        prefixes = prefixes[:max_events]

    print(f"Evaluating {len(prefixes)} events with StraightLineBatchEnv.")

    env_kwargs = dict(
        seed_length=env_cfg.get("seed_length", 3),
        distance_threshold=env_cfg.get("distance_threshold", 25.0),
        max_candidates=env_cfg.get("max_candidates", 30),
        pt_threshold=env_cfg.get("pt_threshold", 2.0),
        abs_eta_max=env_cfg.get("abs_eta_max", 1.5),
        barrel_volumes=tuple(env_cfg.get("barrel_volumes", [8, 13, 17])),
        track_filters=env_cfg.get("track_filters", {}),
    )

    max_tracks = env_cfg.get("max_tracks")

    episode_rewards: List[float] = []
    episode_accuracies: List[float] = []

    for prefix in prefixes:
        event_name = prefix.name
        hits, cells, particles, truth = load_event(prefix)
        env = StraightLineBatchEnv(
            data_loader=[(hits, cells, particles, truth)],
            **env_kwargs,
        )

        observation, _ = env.reset()
        if observation is None:
            print(f"Event {event_name}: no qualifying tracks after filtering.")
            continue

        layer_rewards: List[float] = []
        layer_accuracies: List[float] = []

        steps = 0
        while observation is not None:
            observation, reward, done, _, info = env.step(action=None)
            layer_rewards.append(reward)
            layer_accuracies.append(info.get("accuracy", 0.0))
            steps += 1
            if done:
                break
            if max_tracks is not None and steps >= max_tracks:
                print(f"Event {event_name}: reached max_tracks limit ({max_tracks}).")
                break

        _summarise_episode(event_name, layer_rewards, layer_accuracies)
        episode_rewards.extend(layer_rewards)
        episode_accuracies.extend(layer_accuracies)

    if episode_rewards:
        print("\nOverall summary")
        print("----------------")
        print(f"Total layers processed: {len(episode_rewards)}")
        print(f"Mean reward: {np.mean(episode_rewards):.3f}")
        print(f"Mean accuracy: {np.mean(episode_accuracies):.3f}")
    else:
        print("No qualifying tracks were processed across the selected events.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate StraightLineBatchEnv across TrackML events.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file (reuse multiagent_barrel_config.yaml).",
    )
    args = parser.parse_args()

    run_straight_line_env(args.config)


if __name__ == "__main__":
    main()



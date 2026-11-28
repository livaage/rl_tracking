from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from rl_tracking.analysis.straight_line_propagation_metrics import (
    _fit_line,
    _intersect_layer,
    collect_event_prefixes,
    load_event_hits,
)
from rl_tracking.environment.multiagent_tracking_env import (
    COLS,
    MultiAgentTrackingEnv,
)
from rl_tracking.utils.config_loader import get_nested_value, load_config


@dataclass
class TrackSeedInfo:
    particle_id: int
    origin: np.ndarray
    direction: np.ndarray
    seed_layers: List[int]
    future_layers: List[int]
    seed_end: np.ndarray
    eta: float
    phi: float


@dataclass
class ClosePairInfo:
    pid1: int
    pid2: int
    mean_distance: float
    max_distance: float
    evaluated_layers: int
    eta_diff: float
    phi_diff: float
    origin_distance: float
    seed_end_distance: float


def _default_events_path() -> Path:
    """Infer the default events directory from the training config."""
    config_path = (
        Path(__file__).resolve().parents[2] / "config" / "train_config.yaml"
    )
    fallback = Path(
        "/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/codalab-data"
    ) / "part_1"

    try:
        config = load_config(config_path)
    except FileNotFoundError:
        return fallback
    except Exception:
        return fallback

    data_dir = get_nested_value(config, "data.data_dir")
    base_dir = get_nested_value(config, "data.base_dir")

    path_str = data_dir or base_dir
    if not path_str:
        return fallback

    return Path(path_str)


def _discover_event_prefixes(
    root: Path,
    max_events: Optional[int],
) -> List[Path]:
    """Find event prefixes, descending into part directories if needed."""
    prefixes = collect_event_prefixes(root, max_events)
    if prefixes or max_events == 0:
        return prefixes

    discovered: List[Path] = []
    try:
        child_dirs = sorted(
            [path for path in root.iterdir() if path.is_dir()],
            key=lambda path: path.name,
        )
    except FileNotFoundError:
        return discovered

    for child in child_dirs:
        remaining = (
            None if max_events is None else max_events - len(discovered)
        )
        if remaining is not None and remaining <= 0:
            break
        child_prefixes = collect_event_prefixes(child, remaining)
        discovered.extend(child_prefixes)
        if remaining is not None and len(discovered) >= remaining:
            break

    return discovered


def _group_hits_by_layer(hits: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    layer_groups: Dict[int, pd.DataFrame] = {}
    for layer_id, group in hits.groupby("unique_layer_id"):
        if pd.isna(layer_id):
            continue
        layer_groups[int(layer_id)] = group
    return layer_groups


def _select_particle_ids(
    hits: pd.DataFrame,
    *,
    pt_cut: Optional[float],
    min_unique_layers: int,
) -> List[int]:
    """Select particle IDs matching the environment's particle filters."""
    particle_ids = hits["particle_id"].unique()

    if pt_cut is not None:
        pt_pass = hits[hits["pt"] > pt_cut]["particle_id"].unique()
        particle_ids = np.intersect1d(
            particle_ids,
            pt_pass,
            assume_unique=False,
        )

    if min_unique_layers:
        layer_counts = (
            hits.groupby("particle_id")["unique_layer_id"]
            .nunique()
            .reset_index()
        )
        valid = layer_counts[
            layer_counts["unique_layer_id"] >= min_unique_layers
        ]["particle_id"].to_numpy()
        particle_ids = np.intersect1d(
            particle_ids,
            valid,
            assume_unique=False,
        )

    return sorted(int(pid) for pid in particle_ids)


def _phi_difference_matrix(phi: np.ndarray) -> np.ndarray:
    diff = phi[:, None] - phi[None, :]
    return np.abs(np.arctan2(np.sin(diff), np.cos(diff)))


def _phi_difference_value(phi_a: float, phi_b: float) -> float:
    diff = abs(phi_a - phi_b)
    if diff > np.pi:
        diff = 2 * np.pi - diff
    return diff


def cluster_tracks_simple(
    track_infos: Dict[int, TrackSeedInfo],
    *,
    delta_eta: float,
    delta_phi: float,
    max_origin_distance: float,
    max_last_distance: float,
    max_group_size: Optional[int],
) -> List[List[int]]:
    """Cluster tracks using simple thresholds on seed geometry."""
    if not track_infos:
        return []

    particle_ids = np.array(sorted(track_infos.keys()), dtype=np.int64)
    infos = [track_infos[int(pid)] for pid in particle_ids]

    eta = np.array([info.eta for info in infos], dtype=np.float64)
    phi = np.array([info.phi for info in infos], dtype=np.float64)
    origins = np.stack([info.origin for info in infos], axis=0)
    seed_ends = np.stack([info.seed_end for info in infos], axis=0)

    eta_diff = np.abs(eta[:, None] - eta[None, :])
    phi_diff = _phi_difference_matrix(phi)
    origin_dist = np.linalg.norm(
        origins[:, None, :] - origins[None, :, :], axis=-1
    )
    last_dist = np.linalg.norm(
        seed_ends[:, None, :] - seed_ends[None, :, :], axis=-1
    )

    mask = (
        (eta_diff <= delta_eta)
        & (phi_diff <= delta_phi)
        & (origin_dist <= max_origin_distance)
        & (last_dist <= max_last_distance)
    )

    parent = list(range(len(particle_ids)))

    def find(idx: int) -> int:
        if parent[idx] != idx:
            parent[idx] = find(parent[idx])
        return parent[idx]

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a == root_b:
            return
        if root_a < root_b:
            parent[root_b] = root_a
        else:
            parent[root_a] = root_b

    idx_i, idx_j = np.where(np.triu(mask, k=1))
    for i, j in zip(idx_i, idx_j):
        union(int(i), int(j))

    groups_dict: Dict[int, List[int]] = {}
    for idx, pid in enumerate(particle_ids):
        root = find(idx)
        groups_dict.setdefault(root, []).append(int(pid))

    groups: List[List[int]] = []
    for members in groups_dict.values():
        members.sort()
        if max_group_size and max_group_size > 0:
            for start in range(0, len(members), max_group_size):
                chunk = members[start:start + max_group_size]
                groups.append(chunk)
        else:
            groups.append(members)

    groups.sort(key=lambda grp: (len(grp), grp))
    return groups


def summarize_missed_pairs(
    missed_pairs: set[frozenset[int]],
    close_pairs: Dict[frozenset[int], ClosePairInfo],
    *,
    delta_eta: float,
    delta_phi: float,
    max_origin_distance: float,
    max_last_distance: float,
) -> Dict[str, float]:
    if not missed_pairs:
        return {}

    eta_vals = []
    phi_vals = []
    origin_vals = []
    seed_vals = []
    eta_over = 0
    phi_over = 0
    origin_over = 0
    seed_over = 0

    for pair in missed_pairs:
        info = close_pairs[pair]
        eta_vals.append(info.eta_diff)
        phi_vals.append(info.phi_diff)
        origin_vals.append(info.origin_distance)
        seed_vals.append(info.seed_end_distance)
        if info.eta_diff > delta_eta:
            eta_over += 1
        if info.phi_diff > delta_phi:
            phi_over += 1
        if info.origin_distance > max_origin_distance:
            origin_over += 1
        if info.seed_end_distance > max_last_distance:
            seed_over += 1

    def _stat(values: List[float]) -> Tuple[float, float]:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return 0.0, 0.0
        return float(np.mean(arr)), float(np.std(arr))

    eta_mean, eta_std = _stat(eta_vals)
    phi_mean, phi_std = _stat(phi_vals)
    origin_mean, origin_std = _stat(origin_vals)
    seed_mean, seed_std = _stat(seed_vals)

    total = len(missed_pairs)
    return {
        "count": total,
        "eta_mean": eta_mean,
        "eta_std": eta_std,
        "phi_mean": phi_mean,
        "phi_std": phi_std,
        "origin_mean": origin_mean,
        "origin_std": origin_std,
        "seed_mean": seed_mean,
        "seed_std": seed_std,
        "eta_over_threshold": eta_over,
        "phi_over_threshold": phi_over,
        "origin_over_threshold": origin_over,
        "seed_over_threshold": seed_over,
        "delta_eta": float(delta_eta),
        "delta_phi": float(delta_phi),
        "max_origin_distance": float(max_origin_distance),
        "max_last_distance": float(max_last_distance),
    }


def compute_close_pairs_prefilter(
    track_infos: Dict[int, TrackSeedInfo],
    layer_hits: Dict[int, pd.DataFrame],
    *,
    delta_eta: float,
    delta_phi: float,
    max_origin_distance: float,
    max_last_distance: float,
    min_common_layers: int,
    max_layers: int,
) -> Dict[frozenset[int], ClosePairInfo]:
    """Compute close pairs after filtering with seed-geometry thresholds."""
    if not track_infos:
        return {}

    particle_ids = np.array(sorted(track_infos.keys()), dtype=np.int64)
    infos = [track_infos[int(pid)] for pid in particle_ids]

    eta = np.array([info.eta for info in infos], dtype=np.float64)
    phi = np.array([info.phi for info in infos], dtype=np.float64)
    origins = np.stack([info.origin for info in infos], axis=0)
    seed_ends = np.stack([info.seed_end for info in infos], axis=0)

    eta_diff = np.abs(eta[:, None] - eta[None, :])
    phi_diff = _phi_difference_matrix(phi)
    origin_dist = np.linalg.norm(
        origins[:, None, :] - origins[None, :, :], axis=-1
    )
    last_dist = np.linalg.norm(
        seed_ends[:, None, :] - seed_ends[None, :, :], axis=-1
    )

    mask = (
        (eta_diff <= delta_eta)
        & (phi_diff <= delta_phi)
        & (origin_dist <= max_origin_distance)
        & (last_dist <= max_last_distance)
    )

    close_pairs: Dict[frozenset[int], ClosePairInfo] = {}
    idx_i, idx_j = np.where(np.triu(mask, k=1))
    for i, j in zip(idx_i, idx_j):
        pid_a = int(particle_ids[i])
        pid_b = int(particle_ids[j])
        info_a = track_infos[pid_a]
        info_b = track_infos[pid_b]
        overlap = _pair_closeness(
            info_a,
            info_b,
            layer_hits,
            max_layers,
            min_common_layers,
        )
        if overlap is None:
            continue
        mean_distance, max_distance, used_layers = overlap
        eta_diff_val = abs(info_a.eta - info_b.eta)
        phi_diff_val = _phi_difference_value(info_a.phi, info_b.phi)
        origin_dist_val = float(
            np.linalg.norm(info_a.origin - info_b.origin)
        )
        seed_dist_val = float(
            np.linalg.norm(info_a.seed_end - info_b.seed_end)
        )
        close_pairs[frozenset({pid_a, pid_b})] = ClosePairInfo(
            pid1=pid_a,
            pid2=pid_b,
            mean_distance=mean_distance,
            max_distance=max_distance,
            evaluated_layers=used_layers,
            eta_diff=eta_diff_val,
            phi_diff=phi_diff_val,
            origin_distance=origin_dist_val,
            seed_end_distance=seed_dist_val,
        )

    return close_pairs


def _ensure_columns_for_env(hits: pd.DataFrame) -> np.ndarray:
    """Return an array compatible with the multi-agent environment."""
    env_hits = hits.copy()
    if "phi" not in env_hits.columns:
        env_hits["phi"] = np.arctan2(env_hits["y"], env_hits["x"])
    if "theta" not in env_hits.columns:
        env_hits["theta"] = np.arctan2(env_hits["r"], env_hits["z"])
    for col in COLS:
        if col not in env_hits.columns:
            env_hits[col] = 0.0

    env_hits = env_hits[COLS].fillna(0.0)
    arr = env_hits.to_numpy(dtype=np.float64)
    return arr[None, ...]


def build_track_seed_info(
    hits: pd.DataFrame,
    particle_ids: Iterable[int],
    seed_length: int,
) -> Dict[int, TrackSeedInfo]:
    """Compute straight-line seeds for each particle."""
    track_infos: Dict[int, TrackSeedInfo] = {}
    grouped = hits.groupby("particle_id", sort=False)

    for pid in particle_ids:
        track = grouped.get_group(pid) if pid in grouped.groups else None
        if track is None or track.empty:
            continue

        track = (
            track.dropna(subset=["unique_layer_id"])
            .drop_duplicates(subset="unique_layer_id", keep="first")
            .sort_values(["unique_layer_id", "r", "z"], kind="stable")
        )
        if len(track) <= seed_length:
            continue

        seeds = track.head(seed_length)
        seed_positions = seeds[["x", "y", "z"]].to_numpy(dtype=np.float64)
        origin, direction = _fit_line(seed_positions)
        seed_end = seed_positions[-1]

        seed_layers = seeds["unique_layer_id"].astype(int).tolist()
        future_layers = (
            track["unique_layer_id"].iloc[seed_length:].astype(int).tolist()
        )
        if not future_layers:
            continue

        direction_z = float(np.clip(direction[2], -1.0, 1.0))
        theta = float(np.arccos(direction_z))
        if theta <= 0.0 or theta >= np.pi:
            eta = float("inf") if direction_z > 0 else float("-inf")
        else:
            eta = float(-np.log(np.tan(theta / 2.0)))
        phi = float(np.arctan2(direction[1], direction[0]))

        track_infos[pid] = TrackSeedInfo(
            particle_id=pid,
            origin=origin,
            direction=direction,
            seed_layers=seed_layers,
            future_layers=future_layers,
            seed_end=seed_end,
            eta=eta,
            phi=phi,
        )

    return track_infos


def _pair_closeness(
    info_a: TrackSeedInfo,
    info_b: TrackSeedInfo,
    layer_hits: Dict[int, pd.DataFrame],
    max_layers: int,
    min_common_layers: int,
) -> Optional[Tuple[float, float, int]]:
    """Compute straight-line overlap statistics between two tracks."""
    common_layers = [
        layer
        for layer in info_a.future_layers
        if layer in layer_hits and layer in info_b.future_layers
    ]
    if len(common_layers) < min_common_layers:
        return None

    distances: List[float] = []
    for layer in common_layers[:max_layers]:
        hits_df = layer_hits[layer]
        point_a = _intersect_layer(info_a.origin, info_a.direction, hits_df)
        point_b = _intersect_layer(info_b.origin, info_b.direction, hits_df)
        if point_a is None or point_b is None:
            continue
        distances.append(float(np.linalg.norm(point_a - point_b)))

    if len(distances) < min_common_layers:
        return None

    mean_distance = float(np.mean(distances))
    max_distance = float(np.max(distances))
    return mean_distance, max_distance, len(distances)


def compute_close_pairs(
    track_infos: Dict[int, TrackSeedInfo],
    layer_hits: Dict[int, pd.DataFrame],
    mean_threshold: float,
    max_threshold: float,
    min_common_layers: int,
    max_layers: int,
) -> Dict[frozenset[int], ClosePairInfo]:
    """Identify track pairs whose straight-line extrapolations overlap."""
    close_pairs: Dict[frozenset[int], ClosePairInfo] = {}
    items = sorted(track_infos.items())

    for idx, (pid_a, info_a) in enumerate(items):
        for pid_b, info_b in items[idx + 1:]:
            overlap = _pair_closeness(
                info_a, info_b, layer_hits, max_layers, min_common_layers
            )
            if overlap is None:
                continue

            mean_distance, max_distance, used_layers = overlap
            if (
                mean_distance <= mean_threshold
                and max_distance <= max_threshold
            ):
                eta_diff = abs(info_a.eta - info_b.eta)
                phi_diff = _phi_difference_value(info_a.phi, info_b.phi)
                origin_distance = float(
                    np.linalg.norm(info_a.origin - info_b.origin)
                )
                seed_end_distance = float(
                    np.linalg.norm(info_a.seed_end - info_b.seed_end)
                )
                close_pairs[frozenset({pid_a, pid_b})] = ClosePairInfo(
                    pid1=pid_a,
                    pid2=pid_b,
                    mean_distance=mean_distance,
                    max_distance=max_distance,
                    evaluated_layers=used_layers,
                    eta_diff=eta_diff,
                    phi_diff=phi_diff,
                    origin_distance=origin_distance,
                    seed_end_distance=seed_end_distance,
                )

    return close_pairs


def compute_groups_from_environment(
    env: MultiAgentTrackingEnv,
    available_track_infos: Dict[int, TrackSeedInfo],
) -> List[List[int]]:
    """Use the environment's grouping heuristic to form track batches."""
    groups: List[List[int]] = []
    index = 0
    total = len(env.pids_to_explore)

    while index < total:
        raw_group = env._group_nearby_particles(index)
        if not raw_group:
            break

        group = [
            int(round(pid))
            for pid in raw_group
            if int(round(pid)) in available_track_infos
        ]
        if group:
            groups.append(group)

        index += len(raw_group)

    return groups


def evaluate_event(
    prefix: Path,
    args: argparse.Namespace,
) -> Dict[str, object]:
    hits = load_event_hits(prefix)
    hits = hits.dropna(subset=["unique_layer_id"]).copy()
    hits["unique_layer_id"] = hits["unique_layer_id"].astype(int)

    track_infos: Dict[int, TrackSeedInfo]
    particle_ids: List[int]
    groups: List[List[int]]
    layer_hits = _group_hits_by_layer(hits)

    if args.grouping_mode == "environment":
        env_batch = _ensure_columns_for_env(hits)
        env = MultiAgentTrackingEnv(
            data_loader=[env_batch],
            num_agents=args.num_agents,
            particle_filters={
                "pt": args.pt_cut,
                "nhits_min": args.min_unique_layers,
            },
            deterministic=True,
        )

        if args.max_tracks is not None and args.max_tracks > 0:
            env.pids_to_explore = env.pids_to_explore[: args.max_tracks]

        particle_ids = [int(round(pid)) for pid in env.pids_to_explore]
        track_infos = build_track_seed_info(
            hits,
            particle_ids,
            seed_length=args.seed_length,
        )
        groups = compute_groups_from_environment(env, track_infos)
    else:
        particle_ids = _select_particle_ids(
            hits,
            pt_cut=args.pt_cut,
            min_unique_layers=args.min_unique_layers,
        )
        if args.max_tracks is not None and args.max_tracks > 0:
            particle_ids = particle_ids[: args.max_tracks]

        track_infos = build_track_seed_info(
            hits,
            particle_ids,
            seed_length=args.seed_length,
        )

        groups = cluster_tracks_simple(
            track_infos,
            delta_eta=args.cluster_delta_eta,
            delta_phi=args.cluster_delta_phi,
            max_origin_distance=args.cluster_max_origin_distance,
            max_last_distance=args.cluster_max_last_distance,
            max_group_size=args.cluster_max_group_size or args.num_agents,
        )

    valid_ids = set(track_infos.keys())
    groups = [
        [pid for pid in group if pid in valid_ids] for group in groups
    ]
    groups = [group for group in groups if group]

    if args.closeness_mode == "layer_overlap":
        close_pairs = compute_close_pairs(
            track_infos,
            layer_hits,
            mean_threshold=args.mean_threshold,
            max_threshold=args.max_threshold,
            min_common_layers=args.min_common_layers,
            max_layers=args.max_layers,
        )
    else:
        close_pairs = compute_close_pairs_prefilter(
            track_infos,
            layer_hits,
            delta_eta=args.cluster_delta_eta,
            delta_phi=args.cluster_delta_phi,
            max_origin_distance=args.cluster_max_origin_distance,
            max_last_distance=args.cluster_max_last_distance,
            min_common_layers=args.min_common_layers,
            max_layers=args.max_layers,
        )

    grouped_pairs = {
        frozenset(pair)
        for group in groups
        for pair in itertools.combinations(group, 2)
    }

    close_pair_keys = set(close_pairs.keys())
    captured_pairs = close_pair_keys & grouped_pairs
    missed_pairs = close_pair_keys - grouped_pairs

    missed_summary = summarize_missed_pairs(
        missed_pairs,
        close_pairs,
        delta_eta=args.cluster_delta_eta,
        delta_phi=args.cluster_delta_phi,
        max_origin_distance=args.cluster_max_origin_distance,
        max_last_distance=args.cluster_max_last_distance,
    )

    return {
        "prefix": prefix,
        "num_tracks": len(track_infos),
        "num_close_pairs": len(close_pairs),
        "num_captured_pairs": len(captured_pairs),
        "num_missed_pairs": len(missed_pairs),
        "close_pairs": close_pairs,
        "captured_pairs": captured_pairs,
        "missed_pairs": missed_pairs,
        "groups": groups,
        "missed_summary": missed_summary,
    }


def aggregate_results(
    results: Iterable[Dict[str, object]]
) -> Dict[str, object]:
    summary = {
        "events_evaluated": 0,
        "tracks_total": 0,
        "close_pairs_total": 0,
        "captured_pairs_total": 0,
        "missed_pairs_total": 0,
    }

    for result in results:
        summary["events_evaluated"] += 1
        summary["tracks_total"] += result["num_tracks"]
        summary["close_pairs_total"] += result["num_close_pairs"]
        summary["captured_pairs_total"] += result["num_captured_pairs"]
        summary["missed_pairs_total"] += result["num_missed_pairs"]

    return summary


def print_event_report(
    result: Dict[str, object],
    mean_threshold: float,
    max_threshold: float,
    max_examples: int,
) -> None:
    prefix: Path = result["prefix"]
    print(f"Event: {prefix.name}")
    print(f"  Tracks with seeds: {result['num_tracks']}")
    group_sizes = [len(group) for group in result["groups"]]
    if group_sizes:
        avg_group = sum(group_sizes) / len(group_sizes)
        print(
            f"  Groups formed: {len(group_sizes)} "
            f"(avg size {avg_group:.1f})"
        )
    else:
        print("  Groups formed: 0")
    print(
        "  Close pairs "
        f"(<= {mean_threshold:.1f}cm mean, "
        f"<= {max_threshold:.1f}cm max): "
        f"{result['num_close_pairs']}"
    )
    captured = result["num_captured_pairs"]
    close_total = result["num_close_pairs"] or 1
    recall = captured / close_total * 100.0
    print(
        "  Captured close pairs by grouping: "
        f"{captured} ({recall:5.1f}% recall)"
    )

    missed_pairs: set[frozenset[int]] = result["missed_pairs"]
    if missed_pairs:
        print(f"  Missed close pairs ({len(missed_pairs)}):")
        details = [
            result["close_pairs"][pair_key] for pair_key in missed_pairs
        ]
        details.sort(key=lambda item: item.mean_distance)
        for info in details[:max_examples]:
            print(
                f"    ({info.pid1}, {info.pid2}) "
                f"mean={info.mean_distance:.2f}cm "
                f"max={info.max_distance:.2f}cm "
                f"layers={info.evaluated_layers}"
            )
        summary = result.get("missed_summary") or {}
        if summary:
            print("  Missed-pair feature summary:")
            print(
                f"    Δη mean={summary['eta_mean']:.3f} "
                f"std={summary['eta_std']:.3f} "
                f"(> {summary['delta_eta']:.3f} in "
                f"{summary['eta_over_threshold']}/{summary['count']})"
            )
            print(
                f"    Δφ mean={summary['phi_mean']:.3f} "
                f"std={summary['phi_std']:.3f} "
                f"(> {summary['delta_phi']:.3f} in "
                f"{summary['phi_over_threshold']}/{summary['count']})"
            )
            print(
                "    Seed origin distance "
                f"mean={summary['origin_mean']:.2f}cm "
                f"std={summary['origin_std']:.2f}cm "
                f"(> {summary['max_origin_distance']:.2f}cm in "
                f"{summary['origin_over_threshold']}/{summary['count']})"
            )
            print(
                "    Last seed distance "
                f"mean={summary['seed_mean']:.2f}cm "
                f"std={summary['seed_std']:.2f}cm "
                f"(> {summary['max_last_distance']:.2f}cm in "
                f"{summary['seed_over_threshold']}/{summary['count']})"
            )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate how well the multi-agent grouping captures tracks with "
            "overlapping straight-line seeds."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_default_events_path(),
        help=(
            "Directory containing TrackML event CSV files. "
            "Defaults to the training config data directory."
        ),
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=5,
        help="Maximum number of events to evaluate.",
    )
    parser.add_argument(
        "--num-agents",
        type=int,
        default=3,
        help="Number of agents assumed in the environment grouping.",
    )
    parser.add_argument(
        "--seed-length",
        type=int,
        default=3,
        help="Number of seed hits used to fit the straight line.",
    )
    parser.add_argument(
        "--pt-cut",
        type=float,
        default=0.5,
        help="Minimum transverse momentum (GeV) for tracks to consider.",
    )
    parser.add_argument(
        "--min-unique-layers",
        type=int,
        default=4,
        help="Minimum unique layers required per track.",
    )
    parser.add_argument(
        "--mean-threshold",
        type=float,
        default=5.0,
        help="Maximum mean distance (cm) for tracks to be considered close.",
    )
    parser.add_argument(
        "--max-threshold",
        type=float,
        default=12.5,
        help="Maximum peak distance (cm) for close track classification.",
    )
    parser.add_argument(
        "--min-common-layers",
        type=int,
        default=2,
        help="Minimum overlapping layers to evaluate closeness.",
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=6,
        help="Maximum number of future layers to compare per pair.",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help=(
            "Optional cap on the number of tracks evaluated per event "
            "to aid debugging and reduce runtime."
        ),
    )
    parser.add_argument(
        "--grouping-mode",
        choices=["environment", "simple_cluster"],
        default="environment",
        help="Grouping strategy to evaluate.",
    )
    parser.add_argument(
        "--cluster-delta-eta",
        type=float,
        default=0.2,
        help="Maximum |Δη| to link tracks in simple clustering mode.",
    )
    parser.add_argument(
        "--cluster-delta-phi",
        type=float,
        default=0.15,
        help="Maximum |Δφ| to link tracks in simple clustering mode.",
    )
    parser.add_argument(
        "--cluster-max-origin-distance",
        type=float,
        default=10.0,
        help="Maximum distance between seed centroids (cm) to cluster tracks.",
    )
    parser.add_argument(
        "--cluster-max-last-distance",
        type=float,
        default=15.0,
        help="Maximum distance between last seed hits (cm) to cluster tracks.",
    )
    parser.add_argument(
        "--cluster-max-group-size",
        type=int,
        default=None,
        help=(
            "Optional maximum cluster size for simple grouping mode. "
            "Defaults to num_agents when unspecified."
        ),
    )
    parser.add_argument(
        "--closeness-mode",
        choices=["layer_overlap", "feature_prefilter"],
        default="layer_overlap",
        help=(
            "Method used to identify close-track pairs. "
            "'layer_overlap' runs full per-layer comparisons. "
            "'feature_prefilter' filters by seed geometry "
            "before measuring overlap."
        ),
    )
    parser.add_argument(
        "--max-missed-examples",
        type=int,
        default=5,
        help="Number of missed close-pair examples to print per event.",
    )

    args = parser.parse_args()

    prefixes = _discover_event_prefixes(args.data_dir, args.max_events)
    if not prefixes:
        raise RuntimeError(f"No events found under {args.data_dir}")

    per_event_results = []
    for prefix in prefixes:
        result = evaluate_event(prefix, args)
        per_event_results.append(result)
        print_event_report(
            result,
            mean_threshold=args.mean_threshold,
            max_threshold=args.max_threshold,
            max_examples=args.max_missed_examples,
        )

    summary = aggregate_results(per_event_results)
    if summary["events_evaluated"]:
        total_pairs = summary["close_pairs_total"] or 1
        recall = summary["captured_pairs_total"] / total_pairs * 100.0
        print("Aggregate Summary")
        print("-----------------")
        print(f"Events evaluated:            {summary['events_evaluated']}")
        print(f"Tracks with seeds (total):   {summary['tracks_total']}")
        print(f"Close track pairs (total):   {summary['close_pairs_total']}")
        print(
            f"Captured close pairs:        {summary['captured_pairs_total']} "
            f"({recall:5.1f}% recall)"
        )
        print(f"Missed close pairs:          {summary['missed_pairs_total']}")


if __name__ == "__main__":
    main()

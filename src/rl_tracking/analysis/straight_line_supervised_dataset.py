# Copyright (c) 2025.
# Script to generate supervised dataset for straight-line candidate selection.

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from trackml.dataset import load_event

from rl_tracking.utils.config_loader import load_config
from rl_tracking.environment.tracking_env import (
    STATE_FEATURE_NAMES_FULL,
    STATE_FEATURE_NAMES_REDUCED,
)


SEED_LENGTH = 3
DEFAULT_MAX_CANDIDATES = 10
COORD_SCALE = 300.0
DELTA_SCALE = 50.0
LAYER_SCALE = 50.0
SLOPE_SCALE = 5.0
MOMENTUM_SCALE = 100.0


def load_event_hits(event_prefix: Path) -> pd.DataFrame:
    hits, cells, particles, truth = load_event(event_prefix)
    truth_subset = truth[["hit_id", "particle_id"]].copy()
    merged = hits.merge(truth_subset, on="hit_id", how="inner")
    merged = (
        merged.merge(particles[["particle_id", "px", "py", "pz"]], on="particle_id", how="left")
        .sort_values(
            ["particle_id", "volume_id", "layer_id", "hit_id"],
            kind="stable",
        )
    )
    merged["r"] = np.sqrt(merged.x**2 + merged.y**2)
    merged = merged[merged["particle_id"].notna()].copy()
    merged["particle_id"] = merged["particle_id"].astype(int)
    merged["volume_id"] = merged["volume_id"].astype(int)
    merged["layer_id"] = merged["layer_id"].astype(int)
    merged["unique_layer_id"] = merged["volume_id"] * 100 + merged["layer_id"]
    merged = merged.sort_values(
        ["particle_id", "volume_id", "layer_id", "r", "z"],
        kind="stable",
    )
    return merged.reset_index(drop=True)


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = np.dot(centered.T, centered) / max(len(points) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, -1]
    if np.dot(direction, points[-1] - points[0]) < 0:
        direction = -direction
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        direction /= norm
    return centroid, direction


def project_to_line(point: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    vec = point - origin
    projection = np.dot(vec, direction)
    return origin + projection * direction


def point_to_line_distance(point: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> float:
    vec = point - origin
    projection = np.dot(vec, direction)
    residual = vec - projection * direction
    return float(np.linalg.norm(residual))


def scale_feature(value: float, scale: float, normalize: bool) -> float:
    if not normalize or scale == 0.0:
        return value
    return value / scale


def compute_state_vector(
    accepted_hits: pd.DataFrame,
    line_origin: np.ndarray,
    line_direction: np.ndarray,
    predicted_point: np.ndarray,
    target_layer: float,
    remaining_hits: int,
    total_hits: int,
    normalize: bool,
    state_feature_names: list[str],
) -> np.ndarray:
    last_hit = accepted_hits.iloc[-1]
    z = float(last_hit["z"])
    x = float(last_hit["x"])
    y = float(last_hit["y"])

    feature_values = {name: 0.0 for name in STATE_FEATURE_NAMES_FULL}

    feature_values["last_hit_z_norm"] = scale_feature(z, COORD_SCALE, normalize)
    feature_values["last_hit_x_norm"] = scale_feature(x, COORD_SCALE, normalize)
    feature_values["last_hit_y_norm"] = scale_feature(y, COORD_SCALE, normalize)

    if len(accepted_hits) >= 2:
        prev = accepted_hits.iloc[-2]
        prev_z = float(prev["z"])
        prev_x = float(prev["x"])
        prev_y = float(prev["y"])
        feature_values["delta_z_norm"] = scale_feature(z - prev_z, DELTA_SCALE, normalize)
        feature_values["delta_x_norm"] = scale_feature(x - prev_x, DELTA_SCALE, normalize)
        feature_values["delta_y_norm"] = scale_feature(y - prev_y, DELTA_SCALE, normalize)

    pred_dx = float(predicted_point[0] - x)
    pred_dy = float(predicted_point[1] - y)
    pred_dz = float(predicted_point[2] - z)
    feature_values["predicted_delta_x_norm"] = scale_feature(pred_dx, DELTA_SCALE, normalize)
    feature_values["predicted_delta_y_norm"] = scale_feature(pred_dy, DELTA_SCALE, normalize)
    feature_values["predicted_delta_z_norm"] = scale_feature(pred_dz, DELTA_SCALE, normalize)

    feature_values["target_layer_norm"] = scale_feature(target_layer, LAYER_SCALE, normalize)
    remaining_ratio = remaining_hits / float(total_hits) if total_hits > 0 else 0.0
    feature_values["remaining_ratio"] = remaining_ratio

    dz = line_direction[2]
    if abs(dz) < 1e-9:
        slope_xz = 0.0
        slope_yz = 0.0
    else:
        slope_xz = line_direction[0] / dz
        slope_yz = line_direction[1] / dz
    intercept_x = float(line_origin[0] - slope_xz * line_origin[2])
    intercept_y = float(line_origin[1] - slope_yz * line_origin[2])

    feature_values["slope_xz_norm"] = scale_feature(slope_xz, SLOPE_SCALE, normalize)
    feature_values["slope_yz_norm"] = scale_feature(slope_yz, SLOPE_SCALE, normalize)
    feature_values["intercept_x_norm"] = scale_feature(intercept_x, COORD_SCALE, normalize)
    feature_values["intercept_y_norm"] = scale_feature(intercept_y, COORD_SCALE, normalize)

    direction_vec = accepted_hits.iloc[-1][["x", "y", "z"]].astype(float).to_numpy() - accepted_hits.iloc[0][["x", "y", "z"]].astype(float).to_numpy()
    seed_p_estimate = float(np.linalg.norm(direction_vec))
    seed_pt_estimate = float(np.linalg.norm(direction_vec[:2]))

    feature_values["seed_pt_norm"] = scale_feature(seed_pt_estimate, MOMENTUM_SCALE, normalize)
    feature_values["seed_p_norm"] = scale_feature(seed_p_estimate, MOMENTUM_SCALE, normalize)

    return np.array([feature_values[name] for name in state_feature_names], dtype=np.float32)


@dataclass
class StepRecord:
    event: str
    particle_id: int
    step_index: int
    layer_id: int
    volume_id: int
    state: np.ndarray  # state vector
    candidate_features: np.ndarray  # [max_candidates, 4]
    candidate_mask: np.ndarray  # [max_candidates]
    action: int  # truth index

    def to_dict(self) -> dict:
        data = asdict(self)
        data["state"] = self.state.tolist()
        data["candidate_features"] = self.candidate_features.tolist()
        data["candidate_mask"] = self.candidate_mask.astype(np.int8).tolist()
        return data


def process_event(
    event_path: Path,
    *,
    max_candidates: int,
    min_pt: float,
    state_feature_names: list[str],
    hit_feature_mode: str,
    normalize_state: bool,
) -> list[StepRecord]:
    hits = load_event_hits(event_path)
    if "pt" in hits.columns:
        hits = hits[hits["pt"] >= min_pt]

    records: list[StepRecord] = []
    for particle_id, group in hits.groupby("particle_id", sort=False):
        if len(group) < SEED_LENGTH + 1:
            continue

        accepted = group.iloc[:SEED_LENGTH].copy()
        remaining = group.iloc[SEED_LENGTH:]
        accepted_positions = accepted[["x", "y", "z"]].to_numpy(dtype=np.float64)

        used_ids = set(accepted["hit_id"].astype(int))

        for step_idx, (_, target_row) in enumerate(remaining.iterrows(), start=SEED_LENGTH):
            recent_positions = accepted_positions[-SEED_LENGTH:]
            origin, direction = fit_line(recent_positions)

            layer_mask = (
                (hits["volume_id"] == target_row["volume_id"])
                & (hits["layer_id"] == target_row["layer_id"])
            )
            layer_hits = hits[layer_mask]
            layer_hits = layer_hits[~layer_hits["hit_id"].isin(used_ids)]
            if layer_hits.empty:
                continue

            positions = layer_hits[["x", "y", "z"]].to_numpy(dtype=np.float64)
            hit_ids = layer_hits["hit_id"].astype(int).to_numpy()

            truth_point = target_row[["x", "y", "z"]].to_numpy(dtype=np.float64)
            predicted_point = project_to_line(truth_point, origin, direction)

            line_distances = np.array(
                [point_to_line_distance(pos, origin, direction) for pos in positions],
                dtype=np.float32,
            )

            order = np.argsort(line_distances, kind="stable")
            truth_hit_id = int(target_row["hit_id"])
            truth_all_positions = np.where(hit_ids == truth_hit_id)[0]
            if truth_all_positions.size == 0:
                continue
            truth_pos = int(truth_all_positions[0])

            selected_indices = list(order[:max_candidates])
            if truth_pos not in selected_indices:
                selected_indices.append(truth_pos)
            selected_indices = sorted(selected_indices, key=lambda idx_local: line_distances[idx_local])
            selected_indices = selected_indices[:max_candidates]

            selected_positions = positions[selected_indices]
            selected_ids = hit_ids[selected_indices]
            selected_line_dist = line_distances[selected_indices]

            truth_positions = np.where(selected_ids == truth_hit_id)[0]
            if truth_positions.size == 0:
                continue
            truth_index = int(truth_positions[0])

            candidate_features = np.zeros((max_candidates, 4), dtype=np.float32)
            candidate_mask = np.zeros(max_candidates, dtype=bool)
            for idx_local, (pos, hit_id) in enumerate(zip(selected_positions, selected_ids)):
                r = np.hypot(pos[0], pos[1])
                if hit_feature_mode == "relative":
                    dx, dy, dz = pos - predicted_point
                    pr = np.hypot(predicted_point[0], predicted_point[1])
                    candidate_features[idx_local] = np.array([dx, dy, dz, r - pr], dtype=np.float32)
                else:
                    candidate_features[idx_local] = np.array([pos[0], pos[1], pos[2], r], dtype=np.float32)
                candidate_mask[idx_local] = True

            state_vector = compute_state_vector(
                accepted_hits=accepted,
                line_origin=origin,
                line_direction=direction,
                predicted_point=predicted_point,
                target_layer=float(target_row["unique_layer_id"]),
                remaining_hits=max(len(group) - step_idx, 0),
                total_hits=len(group),
                normalize=normalize_state,
                state_feature_names=state_feature_names,
            )

            record = StepRecord(
                event=event_path.name,
                particle_id=int(particle_id),
                step_index=step_idx,
                layer_id=int(target_row["layer_id"]),
                volume_id=int(target_row["volume_id"]),
                state=state_vector,
                candidate_features=candidate_features,
                candidate_mask=candidate_mask,
                action=truth_index,
            )
            records.append(record)
            used_ids.add(truth_hit_id)
            accepted = pd.concat([accepted, target_row.to_frame().T], ignore_index=True)
            accepted_positions = np.vstack([accepted_positions, target_row[["x", "y", "z"]].to_numpy(dtype=np.float64)])

    return records


def save_records(
    records: list[StepRecord],
    output_path: Path,
    *,
    format: str = "parquet",
    metadata: Optional[dict] = None,
) -> None:
    if not records:
        raise RuntimeError("No records produced; check filters or input data.")

    df = pd.DataFrame([rec.to_dict() for rec in records])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if format == "parquet":
        df.to_parquet(output_path, index=False)
    elif format == "jsonl":
        with output_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict()) + "\n")
    else:
        raise ValueError(f"Unsupported format: {format}")
    print(f"Saved {len(records)} examples to {output_path}")
    if metadata is not None:
        meta_path = output_path.with_suffix(output_path.suffix + ".meta.json")
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to {meta_path}")


def generate_dataset(
    data_dir: Path,
    output_file: Path,
    *,
    max_events: Optional[int],
    max_candidates: int,
    min_pt: float,
    format: str,
    state_feature_mode: str,
    hit_feature_mode: str,
    normalize_state: bool,
) -> None:
    records: list[StepRecord] = []
    state_feature_mode = state_feature_mode.lower()
    state_feature_names = (
        STATE_FEATURE_NAMES_FULL
        if state_feature_mode == "full"
        else STATE_FEATURE_NAMES_REDUCED
    )
    hit_feature_mode = hit_feature_mode.lower()
    if hit_feature_mode not in {"absolute", "relative"}:
        raise ValueError(f"Unsupported hit feature mode: {hit_feature_mode}")

    hit_files: list[Path] = []
    for part_dir in sorted(data_dir.glob("part*")):
        hit_files.extend(sorted(part_dir.glob("event*-hits.csv")))

    if not hit_files:
        raise RuntimeError(f"No event hits files found under {data_dir}.")

    if max_events is not None:
        hit_files = hit_files[:max_events]

    for hits_file in tqdm(hit_files, desc="Processing events"):
        if not hits_file.name.endswith("-hits.csv"):
            continue
        event_prefix = hits_file.with_name(hits_file.stem.replace("-hits", ""))
        event_records = process_event(
            event_prefix,
            max_candidates=max_candidates,
            min_pt=min_pt,
            state_feature_names=state_feature_names,
            hit_feature_mode=hit_feature_mode,
            normalize_state=normalize_state,
        )
        records.extend(event_records)

    metadata = {
        "max_candidates": max_candidates,
        "state_feature_mode": state_feature_mode,
        "state_feature_names": state_feature_names,
        "hit_feature_mode": hit_feature_mode,
        "normalize_state": normalize_state,
        "min_pt": min_pt,
    }
    save_records(records, output_file, format=format, metadata=metadata)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate straight-line supervised dataset")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset file (parquet or jsonl)")
    parser.add_argument("--max-events", type=int, default=None, help="Limit number of events to process")
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES, help="Number of candidates to retain per step")
    parser.add_argument("--min-pt", type=float, default=2.0, help="Minimum particle pt")
    parser.add_argument("--format", type=str, choices=["parquet", "jsonl"], default="parquet")
    parser.add_argument("--config", type=Path, default=Path("config/train_config.yaml"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    env_config = config.get("environment", {})
    particle_filters = env_config.get("particle_filters", {})
    min_pt = args.min_pt
    if isinstance(particle_filters, dict):
        min_pt = particle_filters.get("pt", min_pt)
    max_candidates = env_config.get("max_candidates", args.max_candidates)
    state_feature_mode = env_config.get("state_feature_mode", "full")
    hit_feature_mode = env_config.get("hit_feature_mode", "absolute")
    normalize_state = env_config.get("normalize_state_features", True)

    generate_dataset(
        data_dir=Path("/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/codalab-data"),
        output_file=args.output,
        max_events=args.max_events,
        max_candidates=max_candidates,
        min_pt=min_pt,
        format=args.format,
        state_feature_mode=state_feature_mode,
        hit_feature_mode=hit_feature_mode,
        normalize_state=normalize_state,
    )


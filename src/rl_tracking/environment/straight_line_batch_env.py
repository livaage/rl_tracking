from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from gymnasium import Env
from gymnasium.spaces import Box

from rl_tracking.analysis.straight_line_propagation_metrics import (
    _fit_line,
    _intersect_layer,
)
from rl_tracking.utils.logger import get_logger

logger = get_logger()


@dataclass
class StraightLineTrackState:
    particle_id: int
    positions: np.ndarray  # Sorted truth positions (N, 3)
    layer_ids: np.ndarray  # Corresponding unique_layer_id values
    history: List[np.ndarray]  # Assigned hits used for prediction
    step_index: int  # Next layer index to process
    done: bool

    def current_layer(self) -> Optional[int]:
        if self.done or self.step_index >= len(self.layer_ids):
            return None
        return int(self.layer_ids[self.step_index])


class StraightLineBatchEnv(Env):
    """Propagate barrel tracks together with straight-line extrapolation."""

    metadata = {"render.modes": []}

    def __init__(
        self,
        data_loader,
        seed_length: int = 3,
        distance_threshold: float = 25.0,
        max_candidates: int = 30,
        pt_threshold: float = 2.0,
        abs_eta_max: float = 1.5,
        barrel_volumes: Iterable[int] = (8, 13, 17),
        track_filters: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.data_loader = iter(data_loader)
        self.seed_length = seed_length
        self.distance_threshold = distance_threshold
        self.max_candidates = max_candidates
        self.pt_threshold = pt_threshold
        self.abs_eta_max = abs_eta_max
        self.barrel_volumes = set(barrel_volumes)
        self.track_filters = track_filters or {}

        # Populated on reset
        self.all_hits: pd.DataFrame | None = None
        self.layer_hits: Dict[int, pd.DataFrame] = {}
        self.tracks: List[StraightLineTrackState] = []
        self.truth_hit_ids: Dict[Tuple[int, int], int] = {}
        self.current_layer_id: Optional[int] = None

        # Observation spaces (flattened later)
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(1,),
            dtype=np.float32,
        )
        self.action_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(1,),
            dtype=np.float32,
        )

    # --------------------------------------------- utils
    @staticmethod
    def _build_eta(
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
    ) -> np.ndarray:
        pt = np.hypot(px, py)
        p = np.hypot(pt, pz)
        eps = 1e-9
        numerator = p + pz + eps
        denominator = p - pz + eps
        return 0.5 * np.log(numerator / denominator)

    @staticmethod
    def _predict_next(
        history: List[np.ndarray],
        layer_hits: pd.DataFrame,
    ) -> np.ndarray:
        history_arr = np.asarray(history[-3:], dtype=np.float64)
        centroid, direction = _fit_line(history_arr)
        return _intersect_layer(
            centroid,
            direction,
            layer_hits,
        )

    # --------------------------------------------- filtering
    def _prepare_hits(
        self,
        hits: pd.DataFrame,
        particles: pd.DataFrame,
        truth: pd.DataFrame,
    ) -> pd.DataFrame:
        particle_cols = ["particle_id", "px", "py", "pz", "nhits"]
        merged = hits.merge(truth, on="hit_id", how="inner")
        merged = merged.merge(
            particles[particle_cols],
            on="particle_id",
            how="left",
        )
        merged["r"] = np.hypot(merged["x"], merged["y"])
        merged["pt"] = np.hypot(merged["px"], merged["py"])
        merged["eta"] = self._build_eta(
            merged["px"],
            merged["py"],
            merged["pz"],
        )
        return merged

    def _filter_particles(self, hits: pd.DataFrame) -> pd.DataFrame:
        if hits.empty:
            return hits
        mask = (
            (hits["pt"] > self.pt_threshold)
            & (np.abs(hits["eta"]) <= self.abs_eta_max)
            & hits["volume_id"].isin(self.barrel_volumes)
        )
        hits = hits[mask]

        particle_summary = hits.groupby("particle_id").agg(
            nhits=("hit_id", "count"),
            pt_max=("pt", "max"),
            abs_eta_max=(
                "eta",
                lambda values: np.max(np.abs(values)) if len(values) else 0,
            ),
            min_layer=("unique_layer_id", "min"),
        )
        nhits_min = self.track_filters.get("nhits_min", self.seed_length + 1)
        particle_summary = particle_summary[
            (particle_summary["nhits"] >= nhits_min)
            & (particle_summary["pt_max"] > self.pt_threshold)
            & (particle_summary["abs_eta_max"] <= self.abs_eta_max)
        ]

        valid_ids = particle_summary.index
        return hits[hits["particle_id"].isin(valid_ids)].copy()

    def _build_tracks(
        self,
        hits: pd.DataFrame,
    ) -> List[StraightLineTrackState]:
        tracks: List[StraightLineTrackState] = []
        self.truth_hit_ids.clear()
        grouped = hits.groupby("particle_id")
        for pid, group in grouped:
            group = group.sort_values(
                ["unique_layer_id", "r", "z"],
                kind="stable",
            )
            unique_layers = group["unique_layer_id"].unique()
            if len(unique_layers) <= self.seed_length:
                continue

            # Build ordered positions
            positions = group[["x", "y", "z"]].to_numpy(dtype=np.float64)
            layer_ids = group["unique_layer_id"].to_numpy(dtype=np.int32)

            # Determine seed positions (first seed_length unique layers)
            layer_mask = []
            seen_layers = set()
            for idx, layer in enumerate(layer_ids):
                if layer in seen_layers:
                    continue
                seen_layers.add(layer)
                layer_mask.append(idx)
                if len(seen_layers) >= self.seed_length:
                    break
            if len(layer_mask) < self.seed_length:
                continue

            seed_positions = positions[layer_mask]
            initial_history = [pos.copy() for pos in seed_positions]

            track_state = StraightLineTrackState(
                particle_id=int(pid),
                positions=positions,
                layer_ids=layer_ids,
                history=initial_history,
                step_index=len(initial_history),
                done=False,
            )

            # Store truth hit ids for accuracy tracking
            truth_ids = group["hit_id"].to_numpy(dtype=np.int64)
            for layer, hit_id in zip(layer_ids, truth_ids):
                key = (track_state.particle_id, int(layer))
                self.truth_hit_ids[key] = int(hit_id)

            tracks.append(track_state)
        return tracks

    def _collect_layer_hits(self, hits: pd.DataFrame) -> None:
        self.layer_hits.clear()
        for layer_id, group in hits.groupby("unique_layer_id"):
            self.layer_hits[int(layer_id)] = group.copy()

    # ---------------------------- Gym API
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        if seed is not None:
            self.np_random, _ = np.random.default_rng(seed), None

        try:
            event = next(self.data_loader)
        except StopIteration:
            logger.warning("Dataset exhausted; no more events.")
            return None, {}

        hits, cells, particles, truth = event
        prepared = self._prepare_hits(hits, particles, truth)
        filtered_hits = self._filter_particles(prepared)
        if filtered_hits.empty:
            logger.info(
                "No tracks found after filtering; returning empty observation."
            )
            self.tracks = []
            return None, {}

        self._collect_layer_hits(filtered_hits)
        self.tracks = self._build_tracks(filtered_hits)
        self.current_layer_id = self._next_common_layer()
        observation = self._build_observation()
        return observation, {}

    def step(self, action: Optional[np.ndarray]):
        if not self.tracks or self.current_layer_id is None:
            return None, 0.0, True, False, {}

        (
            candidates,
            candidate_ids,
            candidate_mask,
            distances,
        ) = self._layer_candidates(self.current_layer_id)
        scores = self._compute_scores(action, distances, candidate_mask)
        assignments = self._greedy_assignment(
            scores,
            candidate_mask,
            candidate_ids,
        )

        rewards, accuracy = self._apply_assignments(
            assignments,
            candidates,
            candidate_ids,
        )
        info = {"accuracy": accuracy}

        self.current_layer_id = self._next_common_layer()
        done = self.current_layer_id is None
        if done:
            observation = None
        else:
            observation = self._build_observation()
        reward = float(np.mean(rewards) if rewards else 0.0)
        return observation, reward, done, False, info

    # ------------------------------ helpers
    def _next_common_layer(self) -> Optional[int]:
        active_layers = [
            track.current_layer()
            for track in self.tracks
            if not track.done and track.current_layer() is not None
        ]
        if not active_layers:
            return None
        return min(active_layers)

    def _layer_candidates(self, layer_id: int):
        layer_hits = self.layer_hits.get(layer_id)
        if layer_hits is None or layer_hits.empty:
            shape = (len(self.tracks), self.max_candidates)
            empty = np.zeros((*shape, 3), dtype=np.float32)
            empty_ids = np.full(shape, -1, dtype=np.int64)
            mask = np.zeros(shape, dtype=bool)
            distances = np.full(shape, np.inf, dtype=np.float32)
            return empty, empty_ids, mask, distances

        hit_positions = layer_hits[["x", "y", "z"]].to_numpy(dtype=np.float64)
        hit_ids = layer_hits["hit_id"].to_numpy(dtype=np.int64)

        candidates = np.zeros(
            (len(self.tracks), self.max_candidates, 3),
            dtype=np.float32,
        )
        candidate_ids = np.full(
            (len(self.tracks), self.max_candidates),
            -1,
            dtype=np.int64,
        )
        mask = np.zeros(
            (len(self.tracks), self.max_candidates),
            dtype=bool,
        )
        distances = np.full(
            (len(self.tracks), self.max_candidates),
            np.inf,
            dtype=np.float32,
        )

        for idx, track in enumerate(self.tracks):
            if track.done or track.current_layer() != layer_id:
                continue
            prediction = self._predict_next(track.history, layer_hits)
            diff = hit_positions - prediction[None, :]
            dists = np.linalg.norm(diff, axis=1)
            within = dists <= self.distance_threshold

            if not np.any(within):
                continue

            order = np.argsort(dists[within], kind="stable")
            candidate_indices = order[: self.max_candidates]
            selected_hits = hit_positions[within][candidate_indices]
            selected_dists = dists[within][candidate_indices]
            selected_ids = hit_ids[within][candidate_indices]
            count = len(selected_hits)
            candidates[idx, :count] = selected_hits.astype(np.float32)
            distances[idx, :count] = selected_dists.astype(np.float32)
            candidate_ids[idx, :count] = selected_ids
            mask[idx, :count] = True

        return candidates, candidate_ids, mask, distances

    def _compute_scores(
        self,
        action: Optional[np.ndarray],
        distances: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        base_scores = -distances
        base_scores[~mask] = -np.inf
        if action is None:
            return base_scores
        adjusted = base_scores + action
        adjusted[~mask] = -np.inf
        return adjusted

    def _greedy_assignment(
        self,
        scores: np.ndarray,
        mask: np.ndarray,
        candidate_ids: np.ndarray,
    ) -> Dict[int, Tuple[int, int]]:
        flat_indices = np.argwhere(mask)
        if flat_indices.size == 0:
            return {}

        candidates = [
            (
                int(track_idx),
                int(candidate_idx),
                int(candidate_ids[track_idx, candidate_idx]),
                float(scores[track_idx, candidate_idx]),
            )
            for track_idx, candidate_idx in flat_indices
            if np.isfinite(scores[track_idx, candidate_idx])
        ]
        candidates.sort(key=lambda entry: entry[3], reverse=True)

        used_hits = set()
        assignments: Dict[int, Tuple[int, int]] = {}
        for track_idx, candidate_idx, hit_id, _ in candidates:
            if track_idx in assignments or hit_id in used_hits or hit_id < 0:
                continue
            assignments[track_idx] = (candidate_idx, hit_id)
            used_hits.add(hit_id)
        return assignments

    def _apply_assignments(
        self,
        assignments,
        candidates,
        candidate_ids,
    ):
        rewards = []
        correct = 0
        total = 0

        for idx, track in enumerate(self.tracks):
            layer = track.current_layer()
            if track.done or layer is None:
                continue
            total += 1
            assign = assignments.get(idx)
            if assign is None:
                rewards.append(0.0)
                track.step_index += 1
                if track.step_index >= len(track.layer_ids):
                    track.done = True
                continue

            candidate_idx, hit_id = assign
            candidate_position = candidates[idx, candidate_idx]
            track.history.append(candidate_position.astype(np.float64))
            if len(track.history) > self.seed_length:
                track.history.pop(0)
            track.step_index += 1
            if track.step_index >= len(track.layer_ids):
                track.done = True

            truth_hit_id = self.truth_hit_ids.get((track.particle_id, layer))
            if truth_hit_id is not None and hit_id == truth_hit_id:
                rewards.append(1.0)
                correct += 1
            else:
                rewards.append(0.0)

        accuracy = correct / total if total else 0.0
        return rewards, accuracy

    def _build_observation(self):
        if self.current_layer_id is None:
            return None
        (
            candidates,
            candidate_ids,
            mask,
            distances,
        ) = self._layer_candidates(self.current_layer_id)
        observation = {
            "layer_id": self.current_layer_id,
            "candidates": candidates,
            "candidate_ids": candidate_ids,
            "candidate_mask": mask,
            "distances": distances,
        }
        return observation

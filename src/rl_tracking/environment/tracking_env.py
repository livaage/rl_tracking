from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.spaces import Box, Discrete
from rl_tracking.physics.track import Helix
from rl_tracking.physics.hit_holder import HitHolder
from rl_tracking.utils.logger import get_logger

logger = get_logger()

COLS = [
    'hit_id', 'x', 'y', 'z', 'volume_id', 'layer_id', 'module_id',
    'particle_id', 'tx', 'ty', 'tz', 'tpx', 'tpy', 'tpz', 'weight', 'particle_type',
    'vx', 'vy', 'vz', 'px', 'py', 'pz', 'q', 'nhits', 'r', 'pt',
    'unique_layer_id', 'theta', 'phi'
]


class TrackingEnv:
    def __init__(
        self, 
        data_loader,
        particle_filters=None,  # Dict of particle-level filters
        hit_filters=None,  # Dict of hit-level filters
        use_distance_reward=False,  # Use distance-based reward instead of binary
        use_truth_path_plan=False,  # Use truth-level path plan (all layers in track) instead of lookup
        max_layer_skip=4,  # Max layers to skip ahead when looking for compatible hits
        tolerance_r=2.0,  # Distance tolerance in cm for finding compatible hits
        deterministic=False,  # If True, use deterministic particle ordering (for evaluation)
    ):
        """
        Initialize the environment with a data loader.
        
        Args:
            data_loader: DataLoader that yields event data
            particle_filters: Dict with particle filtering criteria (e.g., {'pt': 2, 'nhits_min': 3, 'nhits_max': 20})
            hit_filters: Dict with hit filtering criteria (e.g., {'exclude_volumes': [7,8,9]})
                         By default, applies no filtering to hits.
            max_layer_skip: Maximum number of layers to skip ahead when looking for compatible hits.
                           If no compatible hits are found in the next max_layer_skip layers,
                           propagation will fail. Default is 4. Increase to be more persistent.
            tolerance_r: Distance tolerance in cm for finding compatible hits.
                       Hits within this 3D distance from the propagated position are considered compatible.
                       Default is 1.0 cm. Increase to find more hits (but may include more false positives).
        """
        self.data_loader = iter(data_loader)  # Streaming file list
        self.all_hits = None  # Stores ALL hits from the current file (for hit finding)
        self.pids_to_explore = []  # Tracks remaining unique values for steps
        self.particle_index = 0  # Tracks current step within the file
        
        # Store filter configurations
        self.particle_filters = particle_filters or {}
        self.hit_filters = hit_filters or {}
        self.use_distance_reward = use_distance_reward
        self.use_truth_path_plan = use_truth_path_plan
        self.max_layer_skip = max_layer_skip
        self.tolerance_r = tolerance_r
        self.deterministic = deterministic  # For deterministic evaluation
        
        # Track distances for statistics
        self.distance_history = []
        self.distance_sum = 0.0
        self.distance_count = 0
        
        self.load_next_file()  # Load the first file
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(4,),
            dtype=np.float32,
        )  # [z, r, x, y]
        self.action_space = Discrete(20)  # Select among up to 20 candidates
        self.hit_number = 0
        
        # Store current comp_hits and rewards for action selection
        self.current_comp_hits = None
        self.current_info = {}
        self.current_truth_info = {}
        self.current_layer_hits = None
        self.current_target_layer = None
        self.max_hits = 20

        # Track accuracy metrics
        self.total_selections = 0
        self.correct_selections = 0
        self.correct_hit_ids_set = set()  # For quick lookup
        self.rank_selection_counts = Counter()
        self.rank_correct_counts = Counter()
        
        # Store last selected hit for evaluation tracking
        self.last_selected_hit = None
        self.last_selected_hit_id = None
        self.last_selected_hit_correct = False
        self.last_selected_hit_layer = None
        self.last_selected_hit_correct_hits_df = None

        physics_dir = Path(__file__).resolve().parent.parent / "physics"
        layer_info_path = physics_dir / "layer_info.csv"
        if layer_info_path.exists():
            try:
                self.layer_info = pd.read_csv(
                    layer_info_path, index_col=0, header=[0, 1]
                )
            except Exception:
                logger.warning(
                    "Unable to load layer_info.csv; layer embeddings "
                    "will be zeros."
                )
                self.layer_info = None
        else:
            self.layer_info = None

    def _apply_particle_selections(self):
        """Select particles based on criteria, keeping them separate from hit filtering."""
        hits = self.all_hits
        
        # Apply particle-level filters
        if self.particle_filters.get('pt', None) is not None:
            hits = hits[hits['pt'] > self.particle_filters['pt']]
            
        if self.particle_filters.get('nhits_min', None) is not None:
            hits = hits[hits['nhits'] >= self.particle_filters['nhits_min']]
            
        if self.particle_filters.get('nhits_max', None) is not None:
            hits = hits[hits['nhits'] <= self.particle_filters['nhits_max']]
        
        # Filter particles to only those with at least 3 unique layers (required for seeding)
        if 'unique_layer_id' in hits.columns:
            particle_unique_layers = hits.groupby('particle_id')['unique_layer_id'].nunique()
            particles_with_3plus_layers = particle_unique_layers[particle_unique_layers >= 3].index
            hits = hits[hits['particle_id'].isin(particles_with_3plus_layers)]
            logger.debug(f"Filtered to {len(particles_with_3plus_layers)} particles with >= 3 unique layers (from {len(particle_unique_layers)} total)")
        
        # Get unique particles that pass the selection
        selected_particles = hits['particle_id'].unique()
        
        self.pids_to_explore = list(selected_particles)
        # CRITICAL: For deterministic evaluation, sort instead of shuffle
        # Shuffling causes different results on each evaluation run
        # For training, shuffling is fine (adds randomness), but for evaluation we need determinism
        if self.deterministic:
            self.pids_to_explore.sort()  # Deterministic sorting for evaluation
        else:
            np.random.shuffle(self.pids_to_explore)  # Random shuffle for training
    
    def _apply_hit_filters(self, hits):
        """
        Apply hit-level filters to the hits DataFrame.
        By default, applies no filtering.
        
        Args:
            hits: DataFrame of hits
            
        Returns:
            Filtered DataFrame of hits
        """
        filtered_hits = hits.copy()
        
        # Apply hit-level filters
        if self.hit_filters.get('exclude_volumes', None) is not None:
            filtered_hits = filtered_hits[~filtered_hits['volume_id'].isin(self.hit_filters['exclude_volumes'])]
        
        if self.hit_filters.get('exclude_layers', None) is not None:
            filtered_hits = filtered_hits[~filtered_hits['unique_layer_id'].isin(self.hit_filters['exclude_layers'])]
        
        # You can add more hit-level filters here as needed
        
        return filtered_hits

    def load_next_file(self):
        """Load the next file and compute the number of steps from the column."""
        try:
            data = next(self.data_loader)  # Get new file's data
            hits = pd.DataFrame(
                data.view(data.shape[1], data.shape[2]),
                columns=COLS)
            
            logger.info(f"Loaded event with {len(hits)} raw hits")
            logger.debug(f"Unique layer IDs: {hits['unique_layer_id'].unique()}")
            
            # Apply hit-level filters (if any)
            #self.all_hits = self._apply_hit_filters(hits)
            self.all_hits = hits
            logger.debug(f"After hit filters: {len(self.all_hits)} hits")
            
            # Apply particle-level selections (for which tracks to reconstruct)
            self._apply_particle_selections()
            
            logger.info(f"Selected {len(self.pids_to_explore)} particles to explore")
            self.particle_index = 0  # Reset index
        except StopIteration:
            self.all_hits = None
            self.pids_to_explore = []  # End of stream

    def reset(self):
        """Reset environment to the start of the current file."""
        if len(self.pids_to_explore) == 0 or self.particle_index >= len(self.pids_to_explore):
            # If the file is exhausted, load a new one
            self.load_next_file()
            self.particle_index = 0
        if self.all_hits is None:
            self.current_comp_hits = None
            self.current_truth_info = {}
            self.current_layer_hits = None
            self.current_target_layer = None
            return None, {}  # No more data

        #if self.hit_number > len(self.current_track):
        self.get_new_track()
        self.hit_number = 0
        # Reset comp_hits storage
        self.current_comp_hits = None
        self.current_truth_info = {}
        self.current_layer_hits = None
        self.current_target_layer = None
        # Reset accuracy tracking for new episode
        episode_accuracy = self.correct_selections / self.total_selections if self.total_selections > 0 else 0.0
        if self.total_selections > 0:
            logger.info(f"Episode accuracy: {episode_accuracy:.3f} ({self.correct_selections}/{self.total_selections})")
        self.total_selections = 0
        self.correct_selections = 0
        # Clear selected hit tracking
        self.last_selected_hit = None
        self.last_selected_hit_id = None
        self.last_selected_hit_correct = False
        self.last_selected_hit_layer = None
        self.last_selected_hit_correct_hits_df = None
        return self.get_current_state()

    def get_new_track(self):
        # Get the current particle's hits from all_hits
        current_pid = self.pids_to_explore[self.particle_index]
        self.current_track = self.all_hits[self.all_hits['particle_id'] == current_pid].copy()
        self.particle_index += 1
        logger.info(f"Loading track for particle {current_pid} with {len(self.current_track)} hits")
        self.helix = Helix(self.current_track, use_truth_path_plan=self.use_truth_path_plan)
        logger.debug(f"Helix start position: x={self.helix.x:.2f}, y={self.helix.y:.2f}, z={self.helix.z:.2f}")
        initial_layer = getattr(self.helix, "initial_start_layer", None)
        if initial_layer is None and len(self.current_track) > 0:
            initial_layer = float(self.current_track.iloc[0]["unique_layer_id"])
        if initial_layer is not None:
            self.helix.current_layer = float(initial_layer)

    def get_current_state(self):
        """Return the current step's data."""
        if self.helix is None or len(self.current_track) == 0:
            return None, {}

        unexplored_layers = self.helix.path_plan[
            self.helix.path_plan > self.helix.current_layer
        ]
        if len(unexplored_layers) == 0:
            return None, {}

        if self.hit_number >= len(self.current_track):
            return None, {}

        target_layer = None
        candidate_hits = None
        for layer_value in unexplored_layers:
            hits_in_layer = self.all_hits[
                self.all_hits["unique_layer_id"] == layer_value
            ]
            if len(hits_in_layer) > 0:
                target_layer = float(layer_value)
                candidate_hits = hits_in_layer.copy()
                break

        if candidate_hits is None or len(candidate_hits) == 0:
            return None, {}

        candidate_hits["distance"] = np.sqrt(
            (candidate_hits["x"] - self.helix.x) ** 2
            + (candidate_hits["y"] - self.helix.y) ** 2
            + (candidate_hits["z"] - self.helix.z) ** 2
        )
        candidate_hits = candidate_hits.sort_values("distance").reset_index(drop=True)

        num_hits = min(len(candidate_hits), self.max_hits)
        selected_hits = candidate_hits.iloc[:num_hits].reset_index(drop=True)
        selected_hits = selected_hits.drop(columns=["distance"], errors="ignore")

        hit_features = np.zeros((self.max_hits, 4), dtype=np.float32)
        hit_mask = np.zeros(self.max_hits, dtype=bool)
        for idx in range(num_hits):
            hit = selected_hits.iloc[idx]
            hit_features[idx] = np.array(
                [
                    float(hit.get("x", 0.0)),
                    float(hit.get("y", 0.0)),
                    float(hit.get("z", 0.0)),
                    float(hit.get("r", 0.0)),
                ],
                dtype=np.float32,
            )
            hit_mask[idx] = True

        truth_df = self.current_track[
            self.current_track["unique_layer_id"] == target_layer
        ].copy()
        has_truth = len(truth_df) > 0
        if has_truth:
            truth_ids = set(int(val) for val in truth_df["hit_id"].values)
            truth_positions = truth_df[["x", "y", "z"]].values.astype(np.float32)
            truth_point = truth_positions.mean(axis=0)
        else:
            truth_ids = set()
            truth_positions = np.zeros((0, 3), dtype=np.float32)
            truth_point = None

        obs = np.array(
            [self.helix.z, self.helix.r0, self.helix.x, self.helix.y],
            dtype=np.float32,
        )

        self.current_layer_hits = selected_hits
        self.current_comp_hits = selected_hits
        self.current_target_layer = target_layer
        self.current_truth_info = {
            "correct_hit_ids": truth_ids,
            "truth_hits_df": truth_df,
            "truth_positions": truth_positions,
            "target_point": truth_point,
            "has_truth": has_truth,
            "correct_in_comp": int(
                bool(
                    set(
                        int(val) for val in selected_hits["hit_id"].values
                    ).intersection(truth_ids)
                )
            ),
        }
        self.helix.correct_hits_df_in_layer = truth_df if has_truth else None
        self.helix.correct_hit_ids_in_layer = truth_ids

        info = {
            "num_comp_hits": int(num_hits),
            "hit_features": hit_features,
            "hit_mask": hit_mask,
            "layer_embedding": self._get_layer_embedding(target_layer),
            "target_layer": target_layer,
            "hit_ids": self._build_hit_id_list(selected_hits),
        }
        self.current_info = info
        return obs, info

    def step(self, action):
        """Take an action and move to the next step.

        Args:
            action: Hit index selected by the policy.

        Returns:
            next_state, reward, done
        """
        reward = 0.0
        selected_hit = None
        is_correct = False

        if self.current_comp_hits is not None and len(self.current_comp_hits) > 0:
            action_idx = max(0, min(action, len(self.current_comp_hits) - 1))
            selected_hit = self.current_comp_hits.iloc[action_idx]
            selected_hit_id = int(selected_hit["hit_id"])

            seed_hit_ids = set()
            if hasattr(self.helix, "seed_hits") and self.helix.seed_hits is not None:
                seed_df = self.helix.seed_hits
                if isinstance(seed_df, pd.DataFrame) and "hit_id" in seed_df.columns:
                    seed_hit_ids = set(seed_df["hit_id"].values.astype(int))

            truth_info = self.current_truth_info or {}
            correct_ids = truth_info.get("correct_hit_ids", set())
            is_correct = selected_hit_id in correct_ids

            reward = 1.0 if is_correct else 0.0
            if self.use_distance_reward and truth_info.get("has_truth", False):
                truth_df = truth_info.get("truth_hits_df")
                if truth_df is None or len(truth_df) == 0:
                    distance = np.inf
                else:
                    distance = HitHolder(self.all_hits).get_distance_to_correct(
                        selected_hit, truth_df
                    )
                if distance != np.inf:
                    self.distance_history.append(distance)
                    self.distance_sum += distance
                    self.distance_count += 1
                    denom = max(self.tolerance_r, 1.0)
                    reward = max(0.0, 1.0 - distance / denom)

            if selected_hit_id not in seed_hit_ids:
                self.total_selections += 1
                if is_correct:
                    self.correct_selections += 1
                self.rank_selection_counts[action_idx] += 1
                if is_correct:
                    self.rank_correct_counts[action_idx] += 1

            self.last_selected_hit = selected_hit
            self.last_selected_hit_id = selected_hit_id
            self.last_selected_hit_correct = is_correct
            self.last_selected_hit_layer = float(
                selected_hit.get("unique_layer_id", self.current_target_layer)
            )
            self.last_selected_hit_correct_hits_df = truth_info.get("truth_hits_df")

            self.helix.x = float(selected_hit["x"])
            self.helix.y = float(selected_hit["y"])
            self.helix.z = float(selected_hit["z"])
            self.helix.r0 = float(
                np.sqrt(self.helix.x * self.helix.x + self.helix.y * self.helix.y)
            )
            self.helix.current_layer = float(
                selected_hit.get("unique_layer_id", self.current_target_layer)
            )
            self.helix.correct_hits_df_in_layer = truth_info.get("truth_hits_df")
            self.helix.correct_hit_ids_in_layer = correct_ids
        else:
            self.last_selected_hit = None
            self.last_selected_hit_id = None
            self.last_selected_hit_correct = False
            self.last_selected_hit_layer = None
            self.last_selected_hit_correct_hits_df = None

        self.hit_number += 1
        self.current_layer_hits = None
        self.current_target_layer = None
        self.current_truth_info = {}

        unexplored_layers = self.helix.path_plan[
            self.helix.path_plan > self.helix.current_layer
        ]
        if len(unexplored_layers) == 0 or self.hit_number >= len(self.current_track):
            self.current_comp_hits = None
            return None, reward, True

        next_obs, _ = self.get_current_state()
        if next_obs is None:
            self.current_comp_hits = None
            return None, 0.0, True

        return next_obs, reward, False

    def _build_hit_id_list(self, hits_df):
        hit_ids = []
        if hits_df is not None and len(hits_df) > 0:
            hit_ids = [int(hid) for hid in hits_df["hit_id"].values]
        while len(hit_ids) < self.max_hits:
            hit_ids.append(-1)
        return hit_ids[: self.max_hits]

    def _get_layer_embedding(self, layer_id):
        if layer_id is None or self.layer_info is None:
            return np.zeros(5, dtype=np.float32)
        if layer_id in self.layer_info.index:
            try:
                row = self.layer_info.loc[layer_id]
                z_median = float(row[("z", "median")])
                r_median = float(row[("r", "median")])
                z_span = float(row[("z", "max")]) - float(row[("z", "min")])
                r_span = float(row[("r", "max")]) - float(row[("r", "min")])
                return np.array(
                    [layer_id, z_median, r_median, z_span, r_span],
                    dtype=np.float32,
                )
            except Exception:
                return np.zeros(5, dtype=np.float32)
        return np.zeros(5, dtype=np.float32)
    def calculate_reward(self, state):
        """Placeholder for reward logic (adjust based on your task)."""
        return 1 if state is not None else 0  # Example: reward for valid step

    def get_rank_selection_metrics(self):
        """
        Return selection statistics keyed by candidate rank.
        """
        metrics = {}
        for rank, total in self.rank_selection_counts.items():
            correct = self.rank_correct_counts.get(rank, 0)
            accuracy = correct / total if total else 0.0
            metrics[int(rank)] = {
                "total": total,
                "correct": correct,
                "accuracy": accuracy,
            }
        return metrics

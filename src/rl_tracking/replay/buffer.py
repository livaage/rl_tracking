import numpy as np
from typing import Tuple
from collections import deque, namedtuple

Experience = namedtuple(
    "Transition",
    [
        "state",
        "action",
        "next_state",
        "reward",
        "done",
        "hit_features",
        "next_hit_features",
        "hit_mask",
        "next_hit_mask",
        "layer_embedding",
        "next_layer_embedding",
        "prop_target",
        "next_prop_target",
        "prop_mask",
        "next_prop_mask",
    ],
)


class ReplayBuffer(object):
    """Replay Buffer for storing past experiences allowing the agent to learn from them.

    Args:
        capacity: size of the buffer
    """

    def __init__(self, capacity):
        self.buffer = deque([], maxlen=capacity)

    def append(self, experience: Experience) -> None:
        """Add experience to the buffer.

        Args:
            experience: tuple (state, action, reward, done, new_state)
        """
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> Tuple:
        if len(self.buffer) == 0:
            raise ValueError("Cannot sample from empty buffer")
        
        # If buffer is smaller than batch_size, sample with replacement
        actual_batch_size = min(batch_size, len(self.buffer))
        replace = batch_size > len(self.buffer)
        indices = np.random.choice(len(self.buffer), actual_batch_size, replace=replace)
        experiences = [self.buffer[idx] for idx in indices]
        (
            states,
            actions,
            next_states,
            rewards,
            dones,
            hit_features,
            next_hit_features,
            hit_masks,
            next_hit_masks,
            layer_embeddings,
            next_layer_embeddings,
            prop_targets,
            next_prop_targets,
            prop_masks,
            next_prop_masks,
        ) = zip(*experiences)
        
        # Ensure all states have consistent shape - convert to numpy arrays and ensure same shape
        # Determine state dimensionality from available samples
        state_dim = None
        for candidate in list(states) + list(next_states):
            if candidate is not None:
                state_dim = len(np.asarray(candidate, dtype=np.float32).flatten())
                break
        if state_dim is None:
            state_dim = 4  # Fallback if all states are None

        states_list = []
        next_states_list = []

        for state, next_state in zip(states, next_states):
            # Handle current state
            if state is None:
                state_arr = np.zeros(state_dim, dtype=np.float32)
            else:
                state_arr = np.asarray(state, dtype=np.float32).flatten()
                if len(state_arr) < state_dim:
                    state_arr = np.pad(state_arr, (0, state_dim - len(state_arr)), mode='constant')
                elif len(state_arr) > state_dim:
                    state_arr = state_arr[:state_dim]

            # Handle next state
            if next_state is None:
                next_state_arr = np.zeros(state_dim, dtype=np.float32)
            else:
                next_state_arr = np.asarray(next_state, dtype=np.float32).flatten()
                if len(next_state_arr) < state_dim:
                    next_state_arr = np.pad(next_state_arr, (0, state_dim - len(next_state_arr)), mode='constant')
                elif len(next_state_arr) > state_dim:
                    next_state_arr = next_state_arr[:state_dim]

            states_list.append(state_arr)
            next_states_list.append(next_state_arr)
        
        # Process hit_features: ensure they're numpy arrays
        hit_features_list = []
        next_hit_features_list = []
        hit_masks_list = []
        next_hit_masks_list = []
        layer_embeddings_list = []
        next_layer_embeddings_list = []
        prop_targets_list = []
        next_prop_targets_list = []
        prop_masks_list = []
        next_prop_masks_list = []

        max_hits = 20
        hit_dim = 4
        layer_dim = 5
        coord_dim = 3

        def _normalize_vector(value, length):
            if value is None:
                return np.zeros(length, dtype=np.float32)
            arr = np.asarray(value, dtype=np.float32).flatten()
            if arr.size < length:
                arr = np.pad(arr, (0, length - arr.size), constant_values=0.0)
            return arr[:length]

        def _normalize_mask(value):
            if value is None:
                return False
            if isinstance(value, (list, tuple, np.ndarray)):
                return bool(np.any(np.asarray(value)))
            return bool(value)

        for (
            hf,
            nhf,
            hm,
            nhm,
            emb,
            nemb,
            pt,
            npt,
            pm,
            npm,
        ) in zip(
            hit_features,
            next_hit_features,
            hit_masks,
            next_hit_masks,
            layer_embeddings,
            next_layer_embeddings,
            prop_targets,
            next_prop_targets,
            prop_masks,
            next_prop_masks,
        ):
            hf_arr = (
                np.asarray(hf, dtype=np.float32)
                if hf is not None
                else np.zeros((max_hits, hit_dim), dtype=np.float32)
            )
            nhf_arr = (
                np.asarray(nhf, dtype=np.float32)
                if nhf is not None
                else np.zeros((max_hits, hit_dim), dtype=np.float32)
            )
            hm_arr = (
                np.asarray(hm, dtype=bool)
                if hm is not None
                else np.zeros(max_hits, dtype=bool)
            )
            nhm_arr = (
                np.asarray(nhm, dtype=bool)
                if nhm is not None
                else np.zeros(max_hits, dtype=bool)
            )

            if hf_arr.ndim != 2:
                hf_arr = np.zeros((max_hits, hit_dim), dtype=np.float32)
            if nhf_arr.ndim != 2:
                nhf_arr = np.zeros((max_hits, hit_dim), dtype=np.float32)

            if hf_arr.shape[0] > max_hits:
                hf_arr = hf_arr[:max_hits]
                hm_arr = hm_arr[:max_hits]
            elif hf_arr.shape[0] < max_hits:
                padding = np.zeros(
                    (max_hits - hf_arr.shape[0], hit_dim), dtype=np.float32
                )
                hf_arr = np.vstack([hf_arr, padding])
                hm_arr = np.pad(
                    hm_arr, (0, max_hits - len(hm_arr)), constant_values=False
                )

            if nhf_arr.shape[0] > max_hits:
                nhf_arr = nhf_arr[:max_hits]
                nhm_arr = nhm_arr[:max_hits]
            elif nhf_arr.shape[0] < max_hits:
                padding = np.zeros(
                    (max_hits - nhf_arr.shape[0], hit_dim), dtype=np.float32
                )
                nhf_arr = np.vstack([nhf_arr, padding])
                nhm_arr = np.pad(
                    nhm_arr, (0, max_hits - len(nhm_arr)), constant_values=False
                )

            if hf_arr.shape[1] > hit_dim:
                hf_arr = hf_arr[:, :hit_dim]
            elif hf_arr.shape[1] < hit_dim:
                hf_arr = np.pad(
                    hf_arr,
                    ((0, 0), (0, hit_dim - hf_arr.shape[1])),
                    mode="constant",
                )

            if nhf_arr.shape[1] > hit_dim:
                nhf_arr = nhf_arr[:, :hit_dim]
            elif nhf_arr.shape[1] < hit_dim:
                nhf_arr = np.pad(
                    nhf_arr,
                    ((0, 0), (0, hit_dim - nhf_arr.shape[1])),
                    mode="constant",
                )

            if len(hm_arr) < max_hits:
                hm_arr = np.pad(
                    hm_arr, (0, max_hits - len(hm_arr)), constant_values=False
                )
            if len(nhm_arr) < max_hits:
                nhm_arr = np.pad(
                    nhm_arr, (0, max_hits - len(nhm_arr)), constant_values=False
                )

            hit_features_list.append(hf_arr)
            next_hit_features_list.append(nhf_arr)
            hit_masks_list.append(hm_arr[:max_hits])
            next_hit_masks_list.append(nhm_arr[:max_hits])

            layer_embeddings_list.append(_normalize_vector(emb, layer_dim))
            next_layer_embeddings_list.append(_normalize_vector(nemb, layer_dim))
            prop_targets_list.append(_normalize_vector(pt, coord_dim))
            next_prop_targets_list.append(_normalize_vector(npt, coord_dim))
            prop_masks_list.append(_normalize_mask(pm))
            next_prop_masks_list.append(_normalize_mask(npm))

        return (
            np.array(states_list, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(next_states_list, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(dones, dtype=bool),
            np.array(hit_features_list, dtype=np.float32),  # [batch_size, max_hits, hit_dim]
            np.array(next_hit_features_list, dtype=np.float32),  # [batch_size, max_hits, hit_dim]
            np.array(hit_masks_list, dtype=bool),  # [batch_size, max_hits]
            np.array(next_hit_masks_list, dtype=bool),  # [batch_size, max_hits]
            np.array(layer_embeddings_list, dtype=np.float32),
            np.array(next_layer_embeddings_list, dtype=np.float32),
            np.array(prop_targets_list, dtype=np.float32),
            np.array(next_prop_targets_list, dtype=np.float32),
            np.array(prop_masks_list, dtype=bool),
            np.array(next_prop_masks_list, dtype=bool),
        )

    def __len__(self):
        return len(self.buffer)
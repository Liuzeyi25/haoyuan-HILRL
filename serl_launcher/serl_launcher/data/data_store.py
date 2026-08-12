from collections import deque
from threading import Lock
from typing import Union, Iterable, Optional

import gymnasium as gym
import jax
import numpy as np
from flax.core import frozen_dict
from serl_launcher.data.replay_buffer import ReplayBuffer
from serl_launcher.data.memory_efficient_replay_buffer import (
    MemoryEfficientReplayBuffer,
)

from agentlace.data.data_store import DataStoreBase


class ReplayBufferDataStore(ReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
    ):
        ReplayBuffer.__init__(self, observation_space, action_space, capacity)
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(ReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(ReplayBufferDataStore, self).sample(*args, **kwargs)

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        # Actor-side data flows to the learner only.
        return []


class MemoryEfficientReplayBufferDataStore(MemoryEfficientReplayBuffer, DataStoreBase):
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        capacity: int,
        image_keys: Iterable[str] = ("image",),
        include_alpha_correction: bool = False,
        include_segment_ids: bool = False,
        **kwargs,
    ):
        MemoryEfficientReplayBuffer.__init__(
            self, observation_space, action_space, capacity,
            pixel_keys=image_keys,
            include_alpha_correction=include_alpha_correction,
            include_segment_ids=include_segment_ids,
            **kwargs
        )
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()

    # ensure thread safety
    def insert(self, *args, **kwargs):
        with self._lock:
            super(MemoryEfficientReplayBufferDataStore, self).insert(*args, **kwargs)

    # ensure thread safety
    def sample(self, *args, **kwargs):
        with self._lock:
            return super(MemoryEfficientReplayBufferDataStore, self).sample(
                *args, **kwargs
            )

    # NOTE: method for DataStoreBase
    def latest_data_id(self):
        return self._insert_index

    # NOTE: method for DataStoreBase
    def get_latest_data(self, from_id: int):
        # Actor-side buffer: 只向 learner 推数据，不从 learner 拉，返回空列表即可
        return []


def populate_data_store(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    Utility function to populate demonstrations data into data_store.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                data_store.insert(transition)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store


def populate_data_store_with_z_axis_only(
    data_store: DataStoreBase,
    demos_path: str,
):
    """
    Utility function to populate demonstrations data into data_store.
    This will remove the x and y cartesian coordinates from the state.
    :return data_store
    """
    import pickle as pkl
    import numpy as np
    from copy import deepcopy

    for demo_path in demos_path:
        with open(demo_path, "rb") as f:
            demo = pkl.load(f)
            for transition in demo:
                tmp = deepcopy(transition)
                tmp["observations"]["state"] = np.concatenate(
                    (
                        tmp["observations"]["state"][:, :4],
                        tmp["observations"]["state"][:, 6][None, ...],
                        tmp["observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                tmp["next_observations"]["state"] = np.concatenate(
                    (
                        tmp["next_observations"]["state"][:, :4],
                        tmp["next_observations"]["state"][:, 6][None, ...],
                        tmp["next_observations"]["state"][:, 10:],
                    ),
                    axis=-1,
                )
                data_store.insert(tmp)
        print(f"Loaded {len(data_store)} transitions.")
    return data_store


# =============================================================================
# PACT Module 3 preference buffer
# =============================================================================

class PreferenceBufferDataStore(DataStoreBase):
    """Thread-safe storage for intervention preference pairs.

    Each entry contains the intervention observation, accepted human action,
    rejected policy action, and the globally unique localized-segment ID.
    Module 2 uses the pair for counterfactual advantage estimation, while
    Module 3 samples the same entries for preference learning.
    """

    def __init__(self, capacity: int = 5000):
        super().__init__(capacity)
        self._capacity = capacity
        self._buffer: deque = deque(maxlen=capacity)
        self._lock = Lock()

    def insert(self, data: dict):
        """Insert an observation/action preference pair and its segment ID."""
        with self._lock:
            self._buffer.append(data)

    def sample(self, batch_size: int) -> Optional[frozen_dict.FrozenDict]:
        """Sample a fixed-size batch, with replacement when necessary."""
        with self._lock:
            n = len(self._buffer)
            if n == 0:
                return None
            indices = np.random.choice(n, size=batch_size, replace=(n < batch_size))
            items = [self._buffer[i] for i in indices]

        # Convert a list of nested dictionaries into stacked arrays.
        batch = {}
        for key in items[0].keys():
            vals = [item[key] for item in items]
            if isinstance(vals[0], dict):
                batch[key] = {}
                for sub_key in vals[0].keys():
                    batch[key][sub_key] = np.stack([v[sub_key] for v in vals], axis=0)
            else:
                batch[key] = np.stack(vals, axis=0)
        return frozen_dict.freeze(batch)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def latest_data_id(self) -> int:
        return len(self)

    def get_by_segment_ids(self, segment_ids: np.ndarray) -> dict:
        """Return preference entries aligned with replay segment IDs.

        Unmatched positions contain zeros and have ``valid_mask=False``.
        """
        with self._lock:
            seg_index = {}
            for item in self._buffer:
                sid = int(item["segment_ids"])
                if sid >= 0:
                    seg_index[sid] = item

        seg_ids_list = segment_ids.tolist()
        matched = [seg_index.get(sid) for sid in seg_ids_list]
        valid_mask = np.array([m is not None for m in matched], dtype=bool)

        # Use any stored preference as a shape template when this batch has no
        # segment match. This lets Module 3 run independently while Module 2
        # receives an all-false validity mask and therefore applies no correction.
        template = next((m for m in matched if m is not None), None)
        if template is None:
            with self._lock:
                template = self._buffer[0] if self._buffer else None
        if template is None:
            return {"valid_mask": valid_mask}

        result = {"valid_mask": valid_mask}
        for key in ("observations", "human_actions", "policy_actions"):
            if key not in template:
                continue
            tmpl_val = template[key]
            if isinstance(tmpl_val, dict):
                result[key] = {}
                for sub_key, sub_val in tmpl_val.items():
                    arr = np.zeros((len(matched), *np.asarray(sub_val).shape),
                                   dtype=np.asarray(sub_val).dtype)
                    for i, m in enumerate(matched):
                        if m is not None:
                            arr[i] = np.asarray(m[key][sub_key])
                    result[key][sub_key] = arr
            else:
                arr = np.zeros((len(matched), *np.asarray(tmpl_val).shape),
                               dtype=np.asarray(tmpl_val).dtype)
                for i, m in enumerate(matched):
                    if m is not None:
                        arr[i] = np.asarray(m[key])
                result[key] = arr
        return result

    def get_latest_data(self, from_id: int):
        # Actor-side buffer: 只向 learner 推数据，不从 learner 拉，返回空列表即可
        return []

"""Interface for converting an environment observation into PPO features."""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class StateEncoder(ABC):
    """Map one observation to a fixed, flat vector of PPO input features."""

    @property
    @abstractmethod
    def expected_shape(self) -> Tuple[int, ...]:
        """Shape of the state vector returned for each observation."""
        raise NotImplementedError

    @abstractmethod
    def encode(self, observation) -> np.ndarray:
        """Construct a state from the observation using the encoder's feature layout."""
        raise NotImplementedError

    def encode_checked(self, observation) -> np.ndarray:
        state = np.asarray(self.encode(observation), dtype=np.float32)
        expected = self.expected_shape
        if state.shape != expected:
            raise ValueError(f"{type(self).__name__} returned state shape {state.shape}, expected {expected}")
        return state

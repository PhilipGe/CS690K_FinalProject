"""The critic interface and a state-value MLP."""

from abc import ABC, abstractmethod

from torch import nn

from .networks import build_mlp, export_numpy_mlp


class Critic(nn.Module, ABC):
    """Predict a scalar value for each observation."""

    @abstractmethod
    def forward(self, obs):
        """Return values with shape obs.shape[:-1]."""
        raise NotImplementedError

    @abstractmethod
    def numpy_snapshot(self):
        """Return a Torch-free callable that predicts values from NumPy observations."""
        raise NotImplementedError


class MLPCritic(Critic):
    def __init__(self, obs_dim, hidden_sizes=(64, 64)):
        super().__init__()
        self.network = build_mlp(obs_dim, 1, output_gain=1.0, hidden_sizes=hidden_sizes)

    def forward(self, obs):
        return self.network(obs).squeeze(-1)

    def numpy_snapshot(self):
        return export_numpy_mlp(self.network, squeeze_output=True)

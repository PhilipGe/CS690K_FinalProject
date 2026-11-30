"""Shared construction and export of the actor and critic MLPs."""

import math

from torch import nn

from .numpy_policy import NumpyMLP


def build_mlp(in_dim, out_dim, output_gain, hidden_sizes=(64, 64)):
    layers = []
    for width in hidden_sizes:
        layer = nn.Linear(in_dim, width)
        nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        in_dim = width
    output = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


def export_numpy_mlp(network, *, squeeze_output=False):
    layers = tuple(
        (layer.weight.detach().cpu().numpy().copy(), layer.bias.detach().cpu().numpy().copy())
        for layer in network if isinstance(layer, nn.Linear)
    )
    return NumpyMLP(layers, squeeze_output)

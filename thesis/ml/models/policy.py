"""MODEL-1 policy and the transforms shared by training and inference."""

import json
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn


class Normalization(TypedDict):
    mean: list[float]
    std: list[float]
    v_max: float
    delta_max: float


def load_norm(path: str | Path) -> Normalization:
    """Read the DATA-1 normalization parameters from a norm.json file."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def normalize_obs(obs56: Tensor, norm: Normalization) -> Tensor:
    """Apply train z-scores along the last dimension, using unit scale for zero std."""
    mean = obs56.new_tensor(norm["mean"])
    std = obs56.new_tensor(norm["std"])
    return (obs56 - mean) / torch.where(std == 0, 1.0, std)


def _action_scale(actions: Tensor, norm: Normalization) -> Tensor:
    return actions.new_tensor([norm["v_max"], norm["delta_max"]])


def normalize_actions(actions: Tensor, norm: Normalization) -> Tensor:
    """Convert physical (v, delta) actions to normalized training targets."""
    return actions / _action_scale(actions, norm)


def denormalize_actions(actions: Tensor, norm: Normalization) -> Tensor:
    """Convert normalized policy outputs to (v, delta) in m/s and radians."""
    return actions * _action_scale(actions, norm)


class PolicyNet(nn.Module):
    """Map z-scored obs56 to normalized speed and steering."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(56, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, obs56: Tensor) -> Tensor:
        logits = self.layers(obs56)
        return torch.stack((logits[..., 0].sigmoid(), logits[..., 1].tanh()), dim=-1)

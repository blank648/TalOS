"""MODEL-1 policy and the transforms shared by training and inference."""

import json
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn


OBS_TRANSFORM_VERSION = "zscore-mask-v1"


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


def normalize_masked_obs_indices(masked_obs_indices: Sequence[int]) -> tuple[int, ...]:
    """Return sorted, unique obs56 indices or reject invalid coordinates."""
    indices = set()
    for index in masked_obs_indices:
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < 56:
            raise ValueError(f"masked_obs_indices must be integers in [0, 55], got {index!r}")
        indices.add(int(index))
    return tuple(sorted(indices))


def preprocess_obs(obs56: Tensor, norm: Normalization, masked_obs_indices: Sequence[int] = ()) -> Tensor:
    """Apply train z-scores and zero the selected normalized coordinates."""
    indices = normalize_masked_obs_indices(masked_obs_indices)
    normalized = normalize_obs(obs56, norm)
    if indices:
        normalized[..., indices] = 0.0
    return normalized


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


class RawObsPolicy(nn.Module):
    """Map raw obs56 to physical actions using the training transform."""

    def __init__(
        self, model: PolicyNet, norm: Normalization, masked_obs_indices: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.model = model
        self.norm = norm
        self.masked_obs_indices = normalize_masked_obs_indices(masked_obs_indices)

    def forward(self, obs56: Tensor) -> Tensor:
        obs = preprocess_obs(obs56, self.norm, self.masked_obs_indices)
        return denormalize_actions(self.model(obs), self.norm)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "RawObsPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("obs_transform_version", OBS_TRANSFORM_VERSION) != OBS_TRANSFORM_VERSION:
            raise ValueError(f"{path}: unsupported observation transform")
        model = PolicyNet().float()
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, checkpoint["norm"], checkpoint.get("masked_obs_indices", ())).eval()

    def export_onnx(self, path: str | Path) -> None:
        """Export the raw-observation policy with a dynamic batch dimension."""
        parameter = next(self.model.parameters())
        torch.onnx.export(
            self, parameter.new_zeros((1, 56)), str(path),
            input_names=["obs56"], output_names=["actions"],
            dynamic_axes={"obs56": {0: "batch"}, "actions": {0: "batch"}},
            opset_version=17, dynamo=False,
        )

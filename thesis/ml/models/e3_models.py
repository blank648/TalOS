"""Frozen MODEL-1 architectures and the shared E3 obs56 mask."""

import torch
from torch import Tensor, nn

from .e3_inputs import E3_MASK
from .policy import Normalization, PolicyNet, preprocess_obs


class _Teacher(nn.Module):
    def __init__(self, lidar_stem: nn.Conv1d, neighbor_width: int) -> None:
        super().__init__()
        self.ego = nn.Linear(8, 128)
        self.lidar = nn.Sequential(lidar_stem, nn.GELU(), nn.Conv1d(32, 128, 4, stride=4))
        self.angle_embedding = nn.Parameter(torch.zeros(9, 128))
        self.neighbors = nn.Linear(neighbor_width, 128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=4, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 2))

    def _actions(
        self, ego: Tensor, scan: Tensor, neighbors: Tensor, padding_mask: Tensor | None = None,
    ) -> Tensor:
        lidar_tokens = self.lidar(scan).transpose(1, 2) + self.angle_embedding
        tokens = torch.cat((self.ego(ego).unsqueeze(1), lidar_tokens, neighbors), dim=1)
        token_mask = None
        if padding_mask is not None:
            # The ego token and all nine LiDAR tokens are always present.
            token_mask = torch.cat((padding_mask.new_zeros((ego.shape[0], 10)), padding_mask), dim=1)
        logits = self.head(self.encoder(tokens, src_key_padding_mask=token_mask)[:, 0])
        return torch.stack((logits[:, 0].sigmoid(), logits[:, 1].tanh()), dim=-1)


class Teacher1a(_Teacher):
    """Predict normalized actions from batched ego/target and privileged inputs."""

    def __init__(self, norm: Normalization) -> None:
        super().__init__(nn.Conv1d(2, 32, 10, stride=10), neighbor_width=9)
        self.norm = Normalization(
            mean=norm["mean"][:8], std=norm["std"][:8],
            v_max=norm["v_max"], delta_max=norm["delta_max"],
        )

    def forward(
        self, ego_target: Tensor, scan360: Tensor, nbrs_all: Tensor, padding_mask: Tensor,
    ) -> Tensor:
        """Take raw obs56[:8], transformed scan/neighbor features and the slot mask."""
        ego = preprocess_obs(ego_target, self.norm, E3_MASK)
        neighbors = self.neighbors(nbrs_all.masked_fill(padding_mask.unsqueeze(-1), 0))
        return self._actions(ego, scan360, neighbors, padding_mask)


class Teacher1b(_Teacher):
    """Predict normalized actions from batched raw obs56."""

    def __init__(self, norm: Normalization) -> None:
        super().__init__(nn.Conv1d(1, 32, 1, stride=1), neighbor_width=4)
        self.norm = norm
        self.slot_embedding = nn.Parameter(torch.zeros(3, 128))

    def forward(self, obs56: Tensor) -> Tensor:
        obs = preprocess_obs(obs56, self.norm, E3_MASK)
        scan = obs[:, 8:44].unsqueeze(1)
        neighbors = self.neighbors(obs[:, 44:].reshape(-1, 3, 4)) + self.slot_embedding
        return self._actions(obs[:, :8], scan, neighbors)


class StudentE3(nn.Module):
    """Shared student for either teacher, with CCR-05 PolicyNet weights and E3 preprocessing."""

    def __init__(self, norm: Normalization) -> None:
        super().__init__()
        self.model = PolicyNet()
        self.norm = norm

    def forward(self, obs56: Tensor) -> Tensor:
        return self.model(preprocess_obs(obs56, self.norm, E3_MASK))

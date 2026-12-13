import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ml.models.e3_models import StudentE3, Teacher1a, Teacher1b
from ml.models.policy import PolicyNet
from ml.train_bc import _deterministic_training


@pytest.fixture(autouse=True)
def deterministic_cpu():
    with _deterministic_training():
        yield


@pytest.fixture
def norm():
    return {"mean": [0.2 * (i + 1) for i in range(56)], "std": [0.5 + i / 56 for i in range(56)],
            "v_max": 0.50, "delta_max": 0.4614}


def _observations():
    rng = torch.Generator().manual_seed(7)
    return (
        torch.randn(2, 56, generator=rng),
        torch.randn(2, 2, 360, generator=rng),
        torch.randn(2, 9, 9, generator=rng),
        torch.tensor([[False] * 5 + [True] * 4, [True] * 9]),
    )


def test_frozen_teacher_architectures_and_exact_parameter_counts(norm):
    obs, scan, neighbors, mask = _observations()
    teacher_cases = [(Teacher1a, (obs[:, :8], scan, neighbors, mask), 551_202, 2, 10, 9),
                     (Teacher1b, (obs,), 550_338, 1, 1, 4)]
    for cls, args, count, channels, kernel, neighbor_width in teacher_cases:
        model = cls(norm)
        assert sum(p.numel() for p in model.parameters()) == count
        assert (model.ego.in_features, model.ego.out_features) == (8, 128)
        assert (model.neighbors.in_features, model.neighbors.out_features) == (neighbor_width, 128)
        stem, gelu, patch = model.lidar
        assert (stem.in_channels, stem.out_channels, stem.kernel_size, stem.stride) == (
            channels, 32, (kernel,), (kernel,),
        )
        assert isinstance(gelu, nn.GELU)
        assert (patch.in_channels, patch.out_channels, patch.kernel_size, patch.stride) == (32, 128, (4,), (4,))
        assert model.angle_embedding.shape == (9, 128)
        assert len(model.encoder.layers) == 4
        for layer in model.encoder.layers:
            assert layer.norm_first and layer.self_attn.batch_first and layer.activation is F.gelu
            assert (layer.self_attn.embed_dim, layer.self_attn.num_heads) == (128, 4)
            assert (layer.linear1.in_features, layer.linear1.out_features) == (128, 256)
            assert (layer.linear2.in_features, layer.linear2.out_features) == (256, 128)
            assert layer.self_attn.dropout == layer.dropout.p == layer.dropout1.p == layer.dropout2.p == 0
        assert isinstance(model.head[0], nn.LayerNorm) and model.head[0].normalized_shape == (128,)
        assert (model.head[1].in_features, model.head[1].out_features) == (128, 2)
        if cls is Teacher1b:
            assert model.slot_embedding.shape == (3, 128)
        else:
            assert not hasattr(model, "slot_embedding")
        out = model(*args)
        assert out.shape == (2, 2)
        assert torch.all((out[:, 0] > 0) & (out[:, 0] < 1) & (out[:, 1].abs() < 1))

    assert sum(p.numel() for p in PolicyNet().parameters()) == 15_682
    for cls, args in [(cls, args) for cls, args, *_ in teacher_cases] + [(StudentE3, (obs,))] * 2:
        results = []
        for _ in range(2):
            torch.manual_seed(23)
            model = cls(norm).cpu().float()
            out = model(*args)
            out.square().sum().backward()
            parameters = tuple(model.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            results.append((out.detach(), *(p.grad for p in parameters)))
        assert all(t.device.type == "cpu" and t.dtype == torch.float32 for t in results[0])
        assert all(torch.equal(first, second) for first, second in zip(*results, strict=True))


def test_transformer_padding_isolation_permutation_and_always_valid_ego(norm):
    obs, scan, neighbors, mask = _observations()
    teacher = Teacher1a(norm).eval()
    observed_masks = []

    def record_mask(_module, _args, kwargs):
        observed_masks.append(kwargs["src_key_padding_mask"])

    teacher.encoder.register_forward_pre_hook(record_mask, with_kwargs=True)
    perm = torch.tensor([6, 4, 7, 5, 0, 8, 3, 1, 2])
    changed = neighbors.masked_fill(mask.unsqueeze(-1), torch.nan)
    with torch.no_grad():
        expected = teacher(obs[:, :8], scan, neighbors, mask)
        isolated = teacher(obs[:, :8], scan, changed, mask)
        permuted = teacher(obs[:, :8], scan, changed[:, perm], mask[:, perm])
        no_neighbors = teacher(obs[1:, :8], scan[1:], neighbors[1:, :0], mask[1:, :0])
    torch.testing.assert_close(isolated, expected, rtol=0, atol=0)
    torch.testing.assert_close(permuted, expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(no_neighbors, expected[1:], rtol=0, atol=1e-6)
    assert torch.isfinite(expected).all()
    assert torch.equal(observed_masks[0], torch.cat((torch.zeros(2, 10, dtype=torch.bool), mask), dim=1))
    assert torch.equal(observed_masks[2][:, 10:], mask[:, perm])
    assert not observed_masks[-1].any()


def test_all_four_models_mask_only_3_after_zscore(norm):
    obs, scan, neighbors, mask = _observations()
    expected = (obs - torch.tensor(norm["mean"])) / torch.tensor(norm["std"])
    assert torch.all(expected[:, [0, 3]] != 0)
    expected[:, 3] = 0
    received = {}

    def record(module, args):
        received[module] = args[0].reshape(len(obs), -1)

    t1a = Teacher1a(norm)
    t1a.ego.register_forward_pre_hook(record)
    t1a(obs[:, :8], scan, neighbors, mask)
    torch.testing.assert_close(received.pop(t1a.ego), expected[:, :8], rtol=0, atol=0)

    t1b = Teacher1b(norm)
    obs_blocks = (t1b.ego, t1b.lidar[0], t1b.neighbors)
    for module in obs_blocks:
        module.register_forward_pre_hook(record)
    t1b(obs)
    torch.testing.assert_close(torch.cat([received.pop(m) for m in obs_blocks], dim=1), expected, rtol=0, atol=0)

    for seed in range(2):
        torch.manual_seed(seed)
        student = StudentE3(norm)
        torch.manual_seed(seed)
        bc = PolicyNet()
        student.model.register_forward_pre_hook(record)
        assert sum(p.numel() for p in student.parameters()) == 15_682
        assert all(torch.equal(weights, bc.state_dict()[name]) for name, weights in student.model.state_dict().items())
        torch.testing.assert_close(student(obs), bc(expected), rtol=0, atol=0)
        torch.testing.assert_close(received.pop(student.model), expected, rtol=0, atol=0)

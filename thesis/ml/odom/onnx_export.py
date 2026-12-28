"""Portable opset-17 raw-window inference and the prescribed parity checks."""

from io import BytesIO

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
import torch

from .operator import FEATURES, HISTORY


EDGE_NAMES = (
    "zero", "mean", "plus_sigma", "minus_sigma", "plus_five_sigma", "minus_five_sigma",
    "max_left", "max_right", "acceleration_step", "braking_step", "alternating_steering", "tiny",
)
PARITY_LIMIT = 1e-5
OPSET = 17


def edge_windows(mean, sigma):
    mean, sigma = np.asarray(mean), np.asarray(sigma)
    rest = np.zeros(5)
    cruise = [0.50, 0, 0, 0, 0]
    alternating = np.tile([0.50, 0.4614, 0, 2, 2], (HISTORY, 1))
    alternating[1::2, [1, 3, 4]] *= -1
    return np.asarray([
        np.zeros(FEATURES), mean, mean + sigma, mean - sigma, mean + 5 * sigma, mean - 5 * sigma,
        np.tile([0.50, 0.4614, 3, 2, 2], HISTORY), np.tile([0.50, -0.4614, 3, -2, -2], HISTORY),
        np.repeat([rest, [0.50, 0, 3, 0, 0]], 5, axis=0).ravel(),
        np.repeat([cruise, [0, 0, -3, 0, 0]], 5, axis=0).ravel(),
        alternating.ravel(), np.tile([1e-7, -1e-7], FEATURES // 2),
    ], dtype=np.float32)


def export_bytes(model):
    stream = BytesIO()
    torch.onnx.export(
        model, torch.zeros((1, FEATURES), dtype=torch.float32), stream,
        input_names=["odom_window"], output_names=["delta_v"],
        dynamic_axes={"odom_window": {0: "batch"}, "delta_v": {0: "batch"}},
        opset_version=OPSET, external_data=False, dynamo=False,
    )
    return stream.getvalue()


def _verify_graph(source, model):
    graph = onnx.load_model_from_string(source)
    if ([(item.domain, item.version) for item in graph.opset_import] != [("", OPSET)]
            or graph.functions or graph.graph.sparse_initializer
            or graph.graph.quantization_annotation):
        raise ValueError("G7: incorrect ONNX opset or unexpected graph extension")
    onnx.checker.check_model(graph, full_check=True)
    for values, name, width in ((graph.graph.input, "odom_window", FEATURES), (graph.graph.output, "delta_v", 2)):
        if len(values) != 1 or values[0].name != name:
            raise ValueError(f"G7: invalid ONNX interface for {name}")
        tensor = values[0].type.tensor_type
        dims = tensor.shape.dim
        if (tensor.elem_type != TensorProto.FLOAT or len(dims) != 2 or dims[0].dim_param != "batch"
                or dims[1].dim_value != width):
            raise ValueError(f"G7: invalid ONNX shape or dtype for {name}")
    initializers = {item.name: item for item in graph.graph.initializer}
    state = model.state_dict()
    if initializers.keys() != state.keys() or len(initializers) != len(graph.graph.initializer):
        raise ValueError("G7: ONNX initializers differ from the final checkpoint")
    for name, item in initializers.items():
        if (item.external_data or item.data_location == TensorProto.EXTERNAL
                or item.data_type != TensorProto.FLOAT
                or not np.array_equal(numpy_helper.to_array(item), state[name].numpy())):
            raise ValueError(f"G7: nonembedded or incorrect ONNX initializer {name}")

    expected = [
        ("Sub", ["mean"]), ("Div", ["scale"]), ("Gemm", ["layers.0.weight", "layers.0.bias"]),
        ("Relu", []), ("Gemm", ["layers.2.weight", "layers.2.bias"]),
        ("Relu", []), ("Gemm", ["layers.4.weight", "layers.4.bias"]),
    ]
    parent = "odom_window"
    for node, (op, inputs) in zip(graph.graph.node, expected, strict=True):
        attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
        if (node.domain or node.op_type != op or list(node.input) != [parent, *inputs] or len(node.output) != 1
                or attributes != ({"alpha": 1.0, "beta": 1.0, "transB": 1} if op == "Gemm" else {})):
            raise ValueError(f"G7: unexpected ONNX node or connectivity at {op}")
        parent = node.output[0]
    if parent != "delta_v":
        raise ValueError("G7: incorrect ONNX graph output")


def check_export(source, model, real, edges):
    """Check graph structure and every input in both single-window and batch modes."""
    _verify_graph(source, model)
    if (real.shape != (1200, FEATURES) or edges.shape != (len(EDGE_NAMES), FEATURES)
            or real.dtype != np.float32 or edges.dtype != np.float32):
        raise ValueError("G7: invalid parity input sets")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
    windows = np.concatenate((real, edges))

    def infer(batch):
        return session.run(["delta_v"], {"odom_window": batch})[0]

    batch_errors = np.abs(model.residual(windows) - infer(windows))
    single_errors = np.concatenate([
        np.abs(model.residual(window) - infer(window)) for window in windows[:, None, :]
    ])
    errors = {
        "real_batch": float(batch_errors[:len(real)].max()),
        "real_single": float(single_errors[:len(real)].max()),
        "edges_batch": float(batch_errors[len(real):].max()),
        "edges_single": float(single_errors[len(real):].max()),
    }
    if not all(np.isfinite(value) and value <= PARITY_LIMIT for value in errors.values()):
        raise ValueError(f"G7: ONNX parity tolerance exceeded: {errors}")
    return errors

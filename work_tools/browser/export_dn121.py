"""
Converts a trained DenseNet-121 into a small file for ONNX Runtime, for example to classify code in a web page.
The weights are stored with 8 bits and one scale for each filter, which makes the file four times smaller. The
calculation itself still uses 32 bits.

Needs: pip install onnx onnxruntime
Usage: python export_dn121.py <model.pth> <network.onnx> [folder with .java files, to compare the decisions]
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation" / "predict_code"))
from predict_code_dn121 import load_model, preprocess_image  # noqa: E402
from transformCodeToImage import code_to_image  # noqa: E402

SMALLEST = 2000  # values. Smaller tensors, such as those of the normalisation, are kept as they are.


def shrink(network):
    """Replaces large weights by whole numbers from -127 to 127 and the scales that restore them."""
    weights, restore = [], []
    for tensor in network.graph.initializer:
        values = numpy_helper.to_array(tensor)
        if values.ndim < 2 or values.size < SMALLEST:
            weights.append(tensor)
            continue
        scale = np.abs(values).reshape(len(values), -1).max(axis=1) / 127
        scale[scale == 0] = 1
        whole = np.round(values / scale.reshape(-1, *[1] * (values.ndim - 1))).astype(np.int8)
        parts = {"whole": whole, "scale": scale.astype(np.float32), "zero": np.zeros(len(scale), np.int8)}
        names = [f"{tensor.name}_{part}" for part in parts]
        weights += [numpy_helper.from_array(array, name) for name, array in zip(names, parts.values())]
        restore.append(helper.make_node("DequantizeLinear", names, [tensor.name], axis=0))
    nodes = restore + list(network.graph.node)
    del network.graph.initializer[:], network.graph.node[:]
    network.graph.initializer.extend(weights)
    network.graph.node.extend(nodes)
    onnx.checker.check_model(network)
    return network


def export(model, target):
    with tempfile.TemporaryDirectory() as folder:
        complete = Path(folder) / "complete.onnx"
        example = torch.zeros(1, 3, 224, 224)
        torch.onnx.export(model, example, str(complete), input_names=["x"], output_names=["y"], opset_version=18, dynamo=False)
        onnx.save(shrink(onnx.load(complete)), target)


def compare(model, target, files):
    import onnxruntime

    session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    differences, changed = [], 0
    for file in files:
        encoded = code_to_image(str(file))
        if encoded["state"] == "bad":
            continue
        image = preprocess_image(encoded["image"])
        with torch.no_grad():
            before = torch.sigmoid(model(image)).item()
        after = 1 / (1 + np.exp(-float(session.run(None, {"x": image.numpy()})[0].item())))
        differences.append(abs(before - after))
        changed += (before > 0.5) != (after > 0.5)
    print(f"{len(differences)} files, {changed} different decisions, "
          f"probabilities differ by {np.mean(differences):.4f} on average and {np.max(differences):.4f} at most")


if __name__ == "__main__":
    trained = load_model(sys.argv[1], torch.device("cpu"))
    export(trained, sys.argv[2])
    print(f"{sys.argv[2]}: {Path(sys.argv[2]).stat().st_size / 1e6:.1f} MB")
    if len(sys.argv) > 3:
        compare(trained, sys.argv[2], sorted(Path(sys.argv[3]).glob("*.java")))

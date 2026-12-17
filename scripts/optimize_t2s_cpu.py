"""Simplify v2Pro prefill attention and share FP32 T2S decoder weights."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

import onnx
from onnx import external_data_helper, helper, numpy_helper

PREFILL = "t2s_fs_decoder.onnx"
STEP = "t2s_s_decoder.onnx"
DATA = "t2s_shared.data"


def simplify_prefill(graph):
    """Remove the exported SDPA fallback for fully masked rows.

    The v2Pro text/prompt mask leaves the diagonal visible. For finite
    attention scores every row therefore has a valid softmax denominator.
    """
    nodes = {v: n for n in graph.node for v in n.output}
    constants = {w.name: w for w in graph.initializer}

    def inputs(value, op):
        node = nodes.get(value)
        if node is None or node.op_type != op or node.domain:
            raise ValueError(f"expected {op} at {value}")
        return tuple(node.input)

    def scalar(name):
        if name not in constants:
            raise ValueError(f"expected constant at {name}")
        return numpy_helper.to_array(constants[name]).item()

    def check_mask(mask):
        # (k >= text_length) & ((q < text_length) | (k > q))
        ge, either = inputs(mask, "And")
        k, length = inputs(ge, "GreaterOrEqual")
        lt, gt = inputs(either, "Or")
        q, limit = inputs(lt, "Less")
        q_pos, q_axis = inputs(q, "Unsqueeze")
        k_pos, k_axis = inputs(k, "Unsqueeze")
        if (limit != length or inputs(gt, "Greater") != (k, q) or q_pos != k_pos
                or scalar(q_axis) != 1 or scalar(k_axis) != 0):
            raise ValueError("expected v2Pro text and causal prompt mask")

    replacements = {}
    removed = set()
    for node in graph.node:
        if node.op_type != "Where" or not node.name.endswith("/self_attn/Where_1"):
            continue
        condition, fallback, probs = node.input
        scores, = inputs(probs, "Softmax")
        _, bias = inputs(scores, "Add")
        mask, masked, visible = inputs(bias, "Where")
        # Some exporters emit Where(Not(mask), 0, -inf) for the same bias.
        if mask in nodes and nodes[mask].op_type == "Not":
            mask, = inputs(mask, "Not")
            masked, visible = visible, masked
        check_mask(mask)
        if (inputs(condition, "IsNaN") != (probs,) or scalar(fallback) != 0
                or scalar(masked) != -float("inf") or scalar(visible) != 0
                or any(a.name == "axis" and a.i != -1 for a in nodes[probs].attribute)):
            raise ValueError("expected v2Pro attention softmax")
        replacements[node.output[0]] = probs
        removed.update((condition, node.output[0]))
    if len(replacements) != 24:
        raise ValueError("expected 24 v2Pro attention layers")
    retained = [n for n in graph.node if not removed.intersection(n.output)]
    for n in retained:
        for i, value in enumerate(n.input):
            n.input[i] = replacements.get(value, value)
    if (any(removed.intersection(n.input) for n in retained)
            or any(v.name in removed for v in graph.output)):
        raise ValueError("unexpected attention fallback consumers")
    del graph.node[:]
    graph.node.extend(retained)


def matrices(graph):
    for w in graph.initializer:
        if (w.data_type == onnx.TensorProto.FLOAT and len(w.dims) == 2
                and len(w.raw_data) >= 512 * 512 * 4):
            yield w


def store(w, offset, length):
    external_data_helper.set_external_data(w, location=DATA, offset=offset, length=length)
    w.ClearField("raw_data")


def share(prefill, step, output):
    """Preserve each operator's original inputs, folding constant transposes at load."""
    candidates = {(tuple(w.dims), hashlib.sha256(w.raw_data).digest()): w
                  for w in matrices(prefill)}
    locations = {}
    restores = []
    names = {w.name for w in step.initializer} | {v for n in step.node for v in n.output}
    for w in list(matrices(step)):
        source = candidates.get((tuple(w.dims), hashlib.sha256(w.raw_data).digest()))
        transpose = source is None
        if transpose:
            raw = numpy_helper.to_array(w).T.tobytes()
            source = candidates.get((tuple(reversed(w.dims)), hashlib.sha256(raw).digest()))
        if source is None:
            continue
        if source.name not in locations:
            location = (output.tell(), len(source.raw_data))
            output.write(source.raw_data)
            locations[source.name] = location
            store(source, *location)
        if transpose:
            original = w.name
            name = original + "_shared_T"
            if name in names or any(x.name == original for x in step.input):
                raise ValueError(f"unexpected decoder initializer name: {original}")
            names.add(name)
            w.name = name
            w.dims[:] = source.dims
            restores.append(helper.make_node("Transpose", [name], [original], perm=[1, 0]))
        store(w, *locations[source.name])
    if not locations:
        raise ValueError("expected matching FP32 T2S matrices")
    for node in reversed(restores):
        step.node.insert(0, node)
    return len(locations)


def write_decoders(source, staged, *, simplify=True, shared=True):
    prefill, step = (onnx.load(source / name) for name in (PREFILL, STEP))
    if simplify:
        simplify_prefill(prefill.graph)
    count = 0
    if shared:
        with (staged / DATA).open("xb") as output:
            count = share(prefill.graph, step.graph, output)
    for name, model in [(PREFILL, prefill), (STEP, step)]:
        path = staged / name
        path.write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(path))
    return count


def build(source, target, *, simplify=True, shared=True):
    source, target = source.resolve(strict=True), target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError("choose a new directory outside the input bundle")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "bundle"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns(PREFILL, STEP))
        count = write_decoders(source, staged, simplify=simplify, shared=shared)
        staged.rename(target)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--share-only", action="store_true", help="keep the original attention graph")
    options.add_argument("--prefill-only", action="store_true", help="keep weights inside each model")
    args = parser.parse_args()
    count = build(args.source, args.target, simplify=not args.share_only, shared=not args.prefill_only)
    print(f"Created {args.target} with {count} shared T2S matrices")

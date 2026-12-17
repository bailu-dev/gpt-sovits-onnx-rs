"""Build a separate CPU bundle from a v2Pro quality streaming export."""

import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from validate_bundle import validate_bundle


def optimize_text(model, *, expand):
    """Rewrite symmetric Q8 projections, preserving any fused output bias."""
    graph = model.graph
    weights = {v.name: v for v in graph.initializer}
    nodes = []
    replaced = set()
    count = 0
    for index, node in enumerate(graph.node):
        if node.domain != "com.microsoft" or node.op_type != "MatMulNBits":
            nodes.append(node)
            continue
        attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (attr.get("bits") != 8 or attr.get("accuracy_level") != 1
                or attr.get("weight_prepacked", 0) or any(node.input[3:5])
                or len(node.input) not in (3, 6)):
            raise ValueError(f"expected symmetric Q8 with FP32 activations: {node.name}")

        x, packed, scales = node.input[:3]
        k, n, block = attr["K"], attr["N"], attr["block_size"]
        blocks = (k + block - 1) // block
        weight, scale = weights[packed], weights[scales]
        if (weight.data_type != TensorProto.UINT8 or list(weight.dims) != [n, blocks, block]
                or scale.data_type != TensorProto.FLOAT or list(scale.dims) != [n, blocks]):
            raise ValueError(f"unexpected Q8 projection layout: {node.name}")
        count += 1
        if not expand:
            # Allow ORT's INT8 activation kernel with the current Q8 weights.
            next(a for a in node.attribute if a.name == "accuracy_level").i = 4
            nodes.append(node)
            continue

        # The symmetric UINT8 representation has implicit zero point 128.
        values = numpy_helper.to_array(weight).astype(np.float32)
        values -= 128
        values *= numpy_helper.to_array(scale)[:, :, None]
        matrix = values.reshape(n, -1)[:, :k].T.copy()
        name = f"cpu_projection_{index}"
        graph.initializer.append(numpy_helper.from_array(matrix, name))
        replaced.update((packed, scales))
        bias = node.input[5] if len(node.input) == 6 else ""
        product = name + "_product" if bias else node.output[0]
        nodes.append(helper.make_node("MatMul", [x, name], [product], name=node.name))
        if bias:
            nodes.append(helper.make_node("Add", [product, bias], node.output, name=name + "_bias"))

    if not count:
        raise ValueError("expected Q8 text projections in the quality bundle")
    if expand:
        del graph.node[:]
        graph.node.extend(nodes)
        live = {value for node in nodes for value in node.input}
        live.update(v.name for v in (*graph.output, *graph.input))
        unused = replaced - live
        for index in reversed(range(len(graph.initializer))):
            if graph.initializer[index].name in unused:
                del graph.initializer[index]
    return count


def incremental(source, staged, scratch):
    from optimize_t2s_cpu import DATA, PREFILL, simplify_prefill, write_decoders
    from vits_condition import CONDITION, split_condition

    if (source / DATA).is_file():
        # A share-only bundle still needs the prefill pass. Preserve external
        # references when editing the graph so both sessions keep sharing.
        prefill = onnx.load(source / PREFILL, load_external_data=False)
        if any(n.op_type == "IsNaN" for n in prefill.graph.node):
            simplify_prefill(prefill.graph)
            (staged / PREFILL).write_bytes(prefill.SerializeToString())
    else:
        count = write_decoders(source, staged)
        print(f"T2S shared {count} matrices", flush=True)
    model = onnx.load(source / "vits.onnx")
    if not any(v.name == "stream_trim_frames" for v in model.graph.input):
        import torch
        from export_windowed_vits import replace_generator

        torch.set_num_threads(4)
        replace_generator(model, scratch)
    condition, decoder = split_condition(model)
    onnx.save(condition, staged / CONDITION)
    onnx.save(decoder, staged / "vits.onnx")


def prepare_text(bundle: Path, profile: str):
    # Keep the source Quality graphs byte-for-byte, including FP32 activations.
    if profile == "incremental":
        return
    for filename in ("bert.onnx", "g2pW.onnx"):
        path = bundle / filename
        model = onnx.load(path)
        if profile == "incremental-fp32" and not any(
                n.op_type == "MatMulNBits" for n in model.graph.node):
            del model
            continue
        count = optimize_text(model, expand=profile != "mixed")
        onnx.save(model, path)
        del model
        print(f"{filename}: {count} projections", flush=True)


def build(source: Path, target: Path, profile: str):
    source = source.resolve(strict=True)
    target = target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError("choose a new output directory outside the input bundle")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "bundle"
        shutil.copytree(source, staged)
        prepare_text(staged, profile)
        if profile in ("incremental", "incremental-fp32"):
            incremental(source, staged, Path(directory))
        elif profile == "mixed":
            from step_decoder import quantize_step_decoder

            step = "t2s_s_decoder.onnx"
            onnx.save(quantize_step_decoder(onnx.load(source / step)), staged / step)
        validate_bundle(staged, expect_pro=True, expect_streaming=True,
                        expect_ordinary=False, expect_qnn=False)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--profile", default="expanded",
                        choices=("expanded", "mixed", "incremental", "incremental-fp32"),
                        help="incremental preserves source text weights, incremental-fp32 expands Q8 projections")
    args = parser.parse_args()
    build(args.source, args.target, args.profile)

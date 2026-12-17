"""Pack v2Pro Quality or Mobile with shared SoVITS weights and exact FP16 storage."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper

from optimize_t2s_cpu import DATA, PREFILL, STEP, store
from validate_bundle import validate_bundle
from vits_condition import CONDITION, split_condition


DESCRIPTORS = ("char_descriptor.weight", "second_order_descriptor.weight")
TEXT_GRAPHS = ("bert.onnx", "g2pW.onnx")
VITS_GRAPHS = ("vits_non_streaming.onnx", "vits.onnx", "vits_ref.onnx", CONDITION)
VITS_DATA = "vits_shared.data"


def quantize_descriptors(graph):
    """Keep all pronunciation columns and expand only the rows selected by Gather."""
    weights = {t.name: t for t in graph.initializer}
    for name in DESCRIPTORS:
        weight = weights.get(name)
        if weight is None or weight.data_type != TensorProto.FLOAT or len(weight.dims) != 2:
            raise ValueError(f"Expected an FP32 descriptor matrix for {name}")
        users = [(i, n) for i, n in enumerate(graph.node) if name in n.input]
        if len(users) != 1:
            raise ValueError(f"Expected a single Gather for {name}")
        pos, gather = users[0]
        if gather.op_type != "Gather" or gather.input[0] != name:
            raise ValueError(f"Expected a single Gather for {name}")
        axis = next((a.i for a in gather.attribute if a.name == "axis"), 0)
        if axis != 0:
            raise ValueError(f"Expected a row lookup for {name}")

        rows = numpy_helper.to_array(weight)
        scales = np.maximum(np.max(np.abs(rows), axis=1, keepdims=True) / 127, 1e-20)
        if not np.isfinite(scales).all():
            raise ValueError(f"Non-finite descriptor in {name}")
        quantized = np.rint(rows / scales).clip(-127, 127).astype(np.int8)
        weight.CopyFrom(numpy_helper.from_array(quantized, name))
        graph.initializer.append(numpy_helper.from_array(scales, name + "_scale"))

        out = gather.output[0]
        gather.output[0] = out + "_i8"
        after = [
            helper.make_node("Gather", [name + "_scale", gather.input[1]], [out + "_s"]),
            helper.make_node("Cast", [out + "_i8"], [out + "_float"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [out + "_float", out + "_s"], [out]),
        ]
        for node in reversed(after):
            graph.node.insert(pos + 1, node)


def pack_constants(graph):
    """Store large FP32 constants as FP16 only when all original bytes round-trip."""
    casts = []
    inputs = {v.name for v in graph.input}
    for weight in graph.initializer:
        if (weight.name in inputs or weight.data_type != TensorProto.FLOAT
                or len(weight.raw_data) < 65536):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            packed = numpy_helper.to_array(weight).astype(np.float16)
            if packed.astype(np.float32).tobytes() != weight.raw_data:
                continue
        name = weight.name
        weight.CopyFrom(numpy_helper.from_array(packed, name + "_fp16_storage"))
        casts.append(helper.make_node("Cast", [weight.name], [name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        graph.node.insert(0, node)
    return len(casts)


def pack_shared_decoders(source, staged):
    """Repack the existing shared T2S ranges once and preserve both graph interfaces."""
    locations = {}
    with (staged / DATA).open("xb") as blob:
        for filename in (PREFILL, STEP):
            model = onnx.load(source / filename, load_external_data=False)
            graph = model.graph
            external = []
            for index, weight in enumerate(graph.initializer):
                if weight.data_location == TensorProto.EXTERNAL:
                    if external_data_helper.ExternalDataInfo(weight).location != DATA:
                        raise ValueError(f"Expected {DATA} for {weight.name}")
                    external.append(index)
            if not external:
                raise ValueError(f"Expected shared weights in {filename}")
            external_data_helper.load_external_data_for_model(model, str(source))
            pack_constants(graph)
            for index in external:
                weight = graph.initializer[index]
                key = (weight.data_type, hashlib.sha256(weight.raw_data).digest())
                if key not in locations:
                    locations[key] = blob.tell(), len(weight.raw_data)
                    blob.write(weight.raw_data)
                store(weight, *locations[key])
            (staged / filename).write_bytes(model.SerializeToString())
    saved = (source / DATA).stat().st_size - (staged / DATA).stat().st_size
    print(f"{DATA}: {len(locations)} shared tensors, {saved / 2**20:.2f} MiB saved")


def pack_graph(src, dst, *, profile):
    model = onnx.load(src, load_external_data=False)
    if any(t.data_location == TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError(f"Expected inline weights in {src.name}")
    if profile == "quality" and src.name in TEXT_GRAPHS:
        ops = {n.op_type for n in model.graph.node}
        if "DynamicQuantizeMatMul" not in ops and not {"DynamicQuantizeLinear", "MatMulInteger"} <= ops:
            raise ValueError(f"Expected dynamic INT8 projections in {src}. Supply --mobile-text-from MOBILE_BUNDLE")
    quantize = False
    if profile in ("mobile", "quality") and src.name == "g2pW.onnx":
        types = {t.name: t.data_type for t in model.graph.initializer}
        quantize = not all(types.get(name) == TensorProto.INT8 for name in DESCRIPTORS)
    if quantize:
        quantize_descriptors(model.graph)
    count = pack_constants(model.graph)
    if count or quantize:
        onnx.checker.check_model(model)
        onnx.save(model, dst)
    else:
        shutil.copy2(src, dst)
    saved = (src.stat().st_size - dst.stat().st_size) / 2**20
    print(f"{src.name}: {count} FP16 constants, {saved:.2f} MiB saved")


def share_vits(bundle):
    """Store matching initializer payloads once, retaining each graph's names and shapes."""
    paths = [bundle / name for name in VITS_GRAPHS if (bundle / name).is_file()]
    if len(paths) < 2:
        return 0
    models = {}
    groups = {}
    for path in paths:
        model = onnx.load(path, load_external_data=False)
        models[path] = model
        for weight in model.graph.initializer:
            if weight.data_location == TensorProto.EXTERNAL:
                raise ValueError(f"Expected inline weights in {path.name}")
            if len(weight.raw_data) >= 1024:
                key = (weight.data_type, hashlib.sha256(weight.raw_data).digest())
                groups.setdefault(key, []).append((path, weight))

    shared = [items for items in groups.values() if len({p for p, _ in items}) > 1]
    if not shared:
        return 0
    before = sum(p.stat().st_size for p in paths)
    data = bundle / VITS_DATA
    with data.open("xb") as blob:
        for items in shared:
            raw = items[0][1].raw_data
            # Align large tensors for memory mapping on Android with 16 KiB pages.
            if len(raw) >= 65536:
                blob.write(bytes(-blob.tell() % 16384))
            offset = blob.tell()
            blob.write(raw)
            for _, weight in items:
                external_data_helper.set_external_data(
                    weight, location=VITS_DATA, offset=offset, length=len(raw)
                )
                weight.ClearField("raw_data")

    for path, model in models.items():
        path.write_bytes(model.SerializeToString())
        onnx.checker.check_model(str(path))
    saved = before - data.stat().st_size - sum(p.stat().st_size for p in paths)
    print(f"{VITS_DATA}: {len(shared)} shared tensors, {saved / 2**20:.2f} MiB saved")
    return len(shared)


def prepare_streaming(source, scratch, *, quality):
    """Normalize ordinary, streaming and incremental Pro exports before packing."""
    from optimize_streaming_cpu import incremental
    from vits_dynamic import split_reference
    from vits_streaming import export as export_stream

    if (source / CONDITION).is_file():
        if quality and not (source / DATA).is_file():
            raise ValueError(f"Expected shared GPT weights ({DATA}) in incremental Quality")
        return source
    if not (source / "vits.onnx").is_file():
        raise ValueError(f"missing model: {source / 'vits.onnx'}")
    bundle = scratch / "incremental"
    shutil.copytree(source, bundle)
    # Upgrade a previously packed Mobile bundle. Rebuild shared offsets after
    # splitting the conditioning tensors, preserving the existing FP16 casts.
    if (bundle / VITS_DATA).is_file():
        for name in VITS_GRAPHS:
            path = bundle / name
            if path.is_file():
                onnx.save(onnx.load(path), path)
        (bundle / VITS_DATA).unlink()
    decoder = bundle / "vits.onnx"
    if not (bundle / "vits_ref.onnx").is_file():
        split = scratch / "split"
        split_reference(decoder, split)
        for graph in split.iterdir():
            graph.replace(bundle / graph.name)
    if not any(x.name == "stream_start_frame" for x in onnx.load(decoder).graph.input):
        whole = bundle / "vits_non_streaming.onnx"
        decoder.replace(whole)
        export_stream(whole, decoder)
    if quality:
        incremental(bundle, bundle, scratch)
    else:
        # Keep the quantized generator and its existing streaming offset.
        condition, render = split_condition(onnx.load(decoder))
        onnx.save(condition, bundle / CONDITION)
        onnx.save(render, decoder)
    return bundle


def build(source, target, *, profile="mobile", share_vits_only=False, mobile_text_from=None):
    quality = profile == "quality" and not share_vits_only
    if mobile_text_from is not None and not quality:
        raise ValueError("--mobile-text-from requires a full --profile quality build")
    source, target = source.resolve(strict=True), target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError("Choose a new output directory outside the source bundle")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        if quality and mobile_text_from is None:
            sibling = source.parent / "mobile"
            mobile_text_from = sibling if (sibling / "bert.onnx").is_file() else source
        if not share_vits_only and profile in ("mobile", "quality"):
            source = prepare_streaming(source, Path(scratch), quality=quality)
        staged = Path(scratch) / "bundle"
        staged.mkdir()
        shared_t2s = not share_vits_only and (source / DATA).is_file()
        if shared_t2s:
            pack_shared_decoders(source, staged)
        for src in sorted(source.iterdir()):
            if shared_t2s and src.name in (PREFILL, STEP, DATA):
                continue
            dst = staged / src.name
            if mobile_text_from is not None and src.name in TEXT_GRAPHS:
                pack_graph(mobile_text_from / src.name, dst, profile=profile)
            elif src.is_dir():
                shutil.copytree(src, dst)
            elif src.suffix == ".onnx" and not share_vits_only:
                pack_graph(src, dst, profile=profile)
            else:
                shutil.copy2(src, dst)
        shared = share_vits(staged)
        if share_vits_only and not shared:
            raise ValueError("Expected matching SoVITS weights across graphs")
        validate_bundle(staged, expect_pro=True, expect_streaming=True,
                        expect_ordinary=False, expect_qnn=False)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--profile", choices=("quality", "quality-original", "mobile"), default="mobile",
                        help="mobile caches SoVITS conditioning, quality also optimizes FP32 GPT, "
                             "quality-original preserves source text graphs and streaming layout")
    parser.add_argument("--mobile-text-from", type=Path, metavar="MOBILE_BUNDLE",
                        help="override the sibling mobile/ or the dynamic INT8 text models in the source")
    parser.add_argument("--share-vits-only", action="store_true",
                        help="Share SoVITS weights in an existing bundle and copy all other files unchanged")
    args = parser.parse_args()
    build(args.source, args.target, profile=args.profile, share_vits_only=args.share_vits_only,
          mobile_text_from=args.mobile_text_from)

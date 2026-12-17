"""Replace the packed v2Pro streaming generator with its PyTorch windowed export."""

import argparse
from pathlib import Path
import shutil
import tempfile

import onnx
from onnx import numpy_helper
import torch

from patch.GPT_SoVITS.module.models_onnx import Generator
from validate_bundle import validate_bundle


class WindowedGenerator(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        # v2Pro uses 512 channels here and v2ProPlus uses 768.
        prefix = "vq_model.dec."
        channels = next(v.dims[0] for v in model.graph.initializer
                        if v.name == prefix + "conv_pre.weight")
        self.dec = Generator(192, "1", [3, 7, 11], [[1, 3, 5]] * 3,
                             [10, 8, 2, 2, 2], channels, [16, 16, 8, 2, 2], 1024)
        self.dec.remove_weight_norm()
        self.dec.pack_upsamples_for_export()
        # The deployed model is the source of truth, including weight-norm
        # removal and the packed phase ordering of all five upsamplers.
        state = {v.name[len(prefix):]: torch.from_numpy(numpy_helper.to_array(v).copy())
                 for v in model.graph.initializer if v.name.startswith(prefix)}
        self.dec.load_state_dict(state, strict=True)

    def forward(self, z, ge, trim):
        return self.dec(z, ge, trim)[0, 0]


def replace_generator(model, directory):
    graph = model.graph
    if {i.name for i in graph.input} != {"text_seq", "pred_semantic", "ge", "stream_start_frame"}:
        raise ValueError("expected a split streaming v2Pro bundle")
    latent = "stream_latent_tail"
    conv = next(n for n in graph.node if n.name == "/vq_model/dec/conv_pre/Conv")
    if conv.input[0] != latent:
        raise ValueError("expected the cropped latent at the generator input")
    generator = WindowedGenerator(model).eval()
    path = directory / "generator.onnx"
    torch.onnx.export(
        generator, (torch.zeros(1, 192, 45), torch.zeros(1, 1024, 1), torch.tensor([11, 8])),
        path, input_names=[latent, "ge", "stream_trim_frames"], output_names=["audio"],
        dynamic_axes={latent: {2: "frames"}, "audio": {0: "samples"}},
        opset_version=20, dynamo=False,
    )
    opset = next(v.version for v in model.opset_import if not v.domain)
    tail = onnx.version_converter.convert_version(onnx.load(path), opset).graph
    # Walk back from the latent to retain the original encoder, noise and flow.
    live = {latent}
    keep = []
    for node in reversed(graph.node):
        if live.intersection(node.output):
            keep.append(node)
            live.update(node.input)
    kept = [w for w in graph.initializer if w.name in live]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    graph.initializer.extend(tail.initializer)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    graph.node.extend(tail.node)
    del graph.value_info[:]
    graph.input.append(tail.input[2])
    onnx.checker.check_model(model)


def export(source, target):
    source, target = source.resolve(strict=True), target.resolve()
    if target.exists() or source in target.parents:
        raise ValueError("choose a new output directory outside the input bundle")
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        root = Path(directory)
        model = onnx.load(source / "vits.onnx")
        replace_generator(model, root)
        staged = root / "bundle"
        shutil.copytree(source, staged)
        onnx.save(model, staged / "vits.onnx")
        validate_bundle(staged, expect_pro=True, expect_streaming=True,
                        expect_ordinary=False, expect_qnn=False)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.target)

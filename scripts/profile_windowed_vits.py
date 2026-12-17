"""Compare packed and windowed PyTorch generator work with identical weights and input."""

import argparse
from collections import Counter
from pathlib import Path
import statistics
import time

import onnx
import torch

from export_windowed_vits import WindowedGenerator
from patch.GPT_SoVITS.module.models_onnx import PolyphaseUpsample


def count_macs(decoder, run):
    """Count dense convolution MACs. A packed upsampler computes at the input rate."""
    work = Counter()
    handles = []

    def hook(name):
        def record(layer, inputs, output):
            length = output.size(-1)
            if isinstance(layer, PolyphaseUpsample):
                length = inputs[0].size(-1) + layer.left + layer.right - layer.weight.size(-1) + 1
            group = name
            if name.startswith("resblocks."):
                group = f"residual_{int(name.split('.')[1]) // decoder.num_kernels}"
            work[group] += length * layer.weight.numel()
        return record

    for name, layer in decoder.named_modules():
        if isinstance(layer, (torch.nn.Conv1d, PolyphaseUpsample)):
            handles.append(layer.register_forward_hook(hook(name)))
    try:
        result = run()
    finally:
        for handle in handles:
            handle.remove()
    return result, work


@torch.inference_mode()
def profile(path, repeats):
    torch.manual_seed(42)
    decoder = WindowedGenerator(onnx.load(path)).eval().dec
    print("Retained stage margins", decoder.stream_halos)
    print("Generator weights and biases", sum(t.numel() for t in decoder.state_dict().values()))
    ge = torch.randn(1, 1024, 1)
    for frames, left, right in [(28, 0, 8), (47, 11, 8), (23, 11, 0), (26, 0, 0)]:
        z = torch.randn(1, 192, frames)
        trim = torch.tensor([left, right])
        runs = [lambda: decoder(z, ge), lambda: decoder(z, ge, trim)]
        full, before = count_macs(decoder, runs[0])
        crop, after = count_macs(decoder, runs[1])
        expected = full[..., left * 640:(frames - right) * 640]
        torch.testing.assert_close(crop, expected, rtol=1e-4, atol=1e-5)
        timings = [[], []]
        for step in range(repeats + 2):
            for index in (step % 2, 1 - step % 2):
                start = time.perf_counter()
                runs[index]()
                if step >= 2:
                    timings[index].append(1000 * (time.perf_counter() - start))
        print("frames, left, right", frames, left, right, "max error", (crop - expected).abs().max().item())
        for work, times in zip((before, after), timings):
            print(f"{sum(work.values())/1e9:.3f} GMAC, {statistics.median(times):.2f} ms",
                  {k: round(v / 1e9, 4) for k, v in work.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vits", type=Path)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(8)
    profile(args.vits, args.repeats)

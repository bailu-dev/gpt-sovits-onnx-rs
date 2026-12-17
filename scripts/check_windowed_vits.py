"""Compare retained PCM with identical latent noise and real semantic inputs."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort

from vits_condition import CONDITION, PREFIX


def session(path):
    model = onnx.load(path)
    noise, = [n for n in model.graph.node if n.op_type == "RandomNormalLike"]
    model.graph.input.append(onnx.helper.make_tensor_value_info(
        noise.output[0], onnx.TensorProto.FLOAT, [1, 192, "noise_frames"]))
    name = noise.output[0]
    model.graph.node.remove(noise)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"]), name


def windows(tokens):
    yield tokens, 0, 0, 0
    if tokens > 14:
        yield 14, 0, 0, 8
    if tokens > 26:
        yield 26, 5, 11, 8
    if tokens > 32:
        yield tokens, 2 * tokens - 23, 11, 0


def compare(source, target, cases, output):
    baseline, noise_name = session(source)
    optimized, other_name = session(target)
    if noise_name != other_name:
        raise ValueError("expected matching VITS noise nodes")
    baseline_trim = any(v.name == "stream_trim_frames" for v in baseline.get_inputs())
    target_trim = any(v.name == "stream_trim_frames" for v in optimized.get_inputs())
    condition = None
    if any(v.name.startswith(PREFIX) for v in optimized.get_inputs()):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        condition = ort.InferenceSession(str(target.with_name(CONDITION)), options,
                                         providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(678)
    writer = csv.writer(output)
    writer.writerow(["segment", "tokens", "start_frame", "left", "right", "samples",
                     "rms_error", "max_error", "full_ms", "window_ms"])
    for index, entry in enumerate(cases):
        tokens = entry["pred_semantic"]
        sentence = {
            "ge": np.asarray(entry["ge"], np.float32).reshape(entry["ge_shape"]),
            "text_seq": np.asarray([entry["text_seq"]], np.int64),
        }
        cached = sentence
        if condition is not None:
            names = [v.name for v in condition.get_outputs()]
            cached = dict(zip(names, condition.run(None, sentence), strict=True))
        for length, start, left, right in windows(len(tokens)):
            feeds = {
                "pred_semantic": np.asarray([[tokens[:length]]], np.int64),
                "stream_start_frame": np.array([start], np.int64),
                noise_name: rng.standard_normal((1, 192, length * 2), dtype=np.float32),
            }
            original = {**sentence, **feeds}
            if baseline_trim:
                original["stream_trim_frames"] = np.zeros(2, np.int64)
            begin = perf_counter()
            full, = baseline.run(None, original)
            middle = perf_counter()
            if target_trim:
                feeds["stream_trim_frames"] = np.array([left, right], np.int64)
            else:
                left = right = 0
            crop, = optimized.run(None, {**cached, **feeds})
            end = perf_counter()
            expected = full[left * 640:len(full) - right * 640]
            np.testing.assert_allclose(crop, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
            error = crop - expected
            writer.writerow([index, length, start, left, right, crop.size,
                             np.sqrt(np.mean(error ** 2)), np.max(np.abs(error)),
                             (middle - begin) * 1000, (end - middle) * 1000])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("inputs", type=Path, help="JSON from the demo's --dump-qnn-inputs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as output:
        compare(args.source, args.target, json.loads(args.inputs.read_text()), output)

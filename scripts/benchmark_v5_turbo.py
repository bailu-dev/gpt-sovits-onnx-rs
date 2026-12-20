"""Run the exported V5 Turbo graphs on real batch-one GPT output."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from subprocess import PIPE, Popen
from time import perf_counter

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from module.models_v5 import (
    V5_MAX_TARGET_CHUNK_FRAMES,
    V5_REFERENCE_FRAMES,
    V5_ROLLING_TAIL_FRAMES,
    V5_TEMPERATURE,
    V5_TOTAL_CHUNK_FRAMES,
    synthesize_v5_mel,
)
from export_v5_turbo import OUTPUT, STEPS, WEIGHTS, load_models, reference


@dataclass(frozen=True)
class Profile:
    dit: str
    vocoder: str = "vocoder"
    frames: int = V5_REFERENCE_FRAMES
    # Entries index the exported time table at t = 0, 0.25, 0.5, 0.75.
    schedule: tuple[int, ...] = tuple(range(STEPS))


PROFILES = {
    "dit": Profile("dit"),
    "dit_int8": Profile("dit_int8"),
    "four_step": Profile("dit_int8", "vocoder_int8", 120),
    "three_step": Profile("dit_int8", "vocoder_int8", 160, (0, 1, 3)),
    "fast": Profile("dit_int8", "vocoder_int8", 240, (0, 2)),
}


class Acoustic:
    def __init__(self, path, threads, variants):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        graphs = {"reference", "features", "condition"}
        for name in variants:
            graphs.update((PROFILES[name].dit, PROFILES[name].vocoder))
        self.sessions = {
            name: ort.InferenceSession(
                str(path / (name + ".onnx")), options, providers=["CPUExecutionProvider"]
            )
            for name in sorted(graphs)
        }

    def run(self, name, **inputs):
        return self.sessions[name].run(None, inputs)[0]

    def features(self, codes, phones, ge):
        return self.run("features", codes=codes, phones=phones, ge=ge)

    def sample(self, ref, target, mel, profile):
        # Same prefix and rolling tail as upstream synthesize_v5_mel.
        n = ref.shape[-1]
        width = min(V5_TOTAL_CHUNK_FRAMES - n, V5_MAX_TARGET_CHUNK_FRAMES)
        parts = []
        dit_time = 0
        prefix, prompt = ref, mel
        for i in range(0, target.shape[-1], width):
            chunk = target[..., i : i + width]
            features = np.concatenate([prefix, chunk], axis=2)
            state = torch.randn(1, 100, features.shape[-1]).numpy() * V5_TEMPERATURE
            state[..., :n] = 0
            padded = np.zeros_like(state)
            padded[..., :n] = prompt
            cond = self.run("condition", features=features, prompt=padded)
            before = perf_counter()
            for j, end in zip(profile.schedule, profile.schedule[1:] + (STEPS,)):
                v = self.run(profile.dit, noise=state, condition=cond, step=np.asarray(j, np.int64))
                state += v * ((end - j) / STEPS)
                state[..., :n] = 0
            dit_time += perf_counter() - before
            parts.append(state[..., n:])
            if i + width < target.shape[-1]:
                tail = min(n, V5_ROLLING_TAIL_FRAMES, chunk.shape[-1])
                prefix = np.concatenate([ref[..., : n - tail], chunk[..., -tail:]], axis=2)
                prompt = np.concatenate([mel[..., : n - tail], parts[-1][..., -tail:]], axis=2)
        return np.concatenate(parts, axis=2), len(parts), dit_time


def error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Invalid tensors {a.shape}, {b.shape}")
    return dict(
        max_abs=float(abs(a - b).max()),
        rms=float(np.sqrt(np.mean((a - b) ** 2))),
        relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
    )


def read_ids(process, text=None):
    if text is not None:
        process.stdin.write(text + "\n")
        process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Rust GPT frontend exited before returning token IDs")
    result = json.loads(line)
    codes = np.asarray(result["codes"], np.int64).reshape(1, 1, -1)
    phones = np.asarray(result["phones"], np.int64).reshape(1, -1)
    return codes, phones


def align_reference(features, mel, frames):
    end = min(features.shape[-1], mel.shape[-1])
    start = max(0, end - frames)
    return features[..., start:end], mel[..., start:end]


def compare(args, spec, mel, ref_ids, outputs):
    model, vocoder = load_models(args.weights)
    spec_t = torch.from_numpy(spec)
    ref, ge = model.decode_encp(*map(torch.from_numpy, ref_ids), spec_t)
    ref, mel = align_reference(ref, mel, args.reference_frames or V5_REFERENCE_FRAMES)
    checks = []
    for i, (codes, phones, target, pred, pcm) in enumerate(outputs):
        z, _ = model.decode_encp(torch.from_numpy(codes), torch.from_numpy(phones), spec_t, ge)
        torch.manual_seed(42)
        original = synthesize_v5_mel(model, ref, z, torch.from_numpy(mel))
        out = vocoder((original + 1) * 7 - 12)
        checks.append(
            dict(
                target=error(target, z.numpy()),
                mel=error(pred, original.numpy()),
                pcm=error(pcm, out.numpy()),
            )
        )
        print("vs PyTorch", i, checks[-1], flush=True)
        sf.write(args.output / f"{i}-torch.wav", out.numpy().ravel(), 48000, subtype="FLOAT")
    (args.output / "errors.json").write_text(json.dumps(checks, indent=2))
    if any(row["mel"]["max_abs"] > 1e-3 or row["pcm"]["rms"] > 1e-4 for row in checks):
        raise ValueError("FP32 export drifted from the original V5 Turbo sampler")


def benchmark(args, process):
    ref_ids = read_ids(process)
    spec, original_mel = reference(args.ref)
    variants = args.profiles or (["dit", "dit_int8"] if args.int8 else ["dit"])
    net = Acoustic(args.model, args.threads, variants)
    ge = net.run("reference", spec=spec)
    ref = net.features(*ref_ids, ge)
    references = {
        name: align_reference(ref, original_mel, args.reference_frames or PROFILES[name].frames)
        for name in variants
    }
    texts = [t.strip() for t in args.corpus.read_text().splitlines() if t.strip()]
    if not texts:
        raise ValueError("Empty corpus")
    rows, outputs = [], []
    for i, text in enumerate(texts):
        ids = None
        for run in range(args.runs + 1):
            offset = run % len(variants)
            order = variants[offset:] + variants[:offset]
            for variant in order:
                profile = PROFILES[variant]
                prompt, mel = references[variant]
                torch.manual_seed(42)
                start = perf_counter()
                codes, phones = read_ids(process, text)
                decoded = perf_counter()
                target = net.features(codes, phones, ge)
                ready = perf_counter()
                pred, chunks, dit = net.sample(prompt, target, mel, profile)
                sampled = perf_counter()
                pcm = net.run(profile.vocoder, mel=(pred + 1) * 7 - 12)
                stop = perf_counter()
                if ids is None:
                    ids = codes, phones
                elif not (np.array_equal(ids[0], codes) and np.array_equal(ids[1], phones)):
                    raise ValueError("GPT input changed between repeats")
                if (
                    pcm.shape != (1, 1, codes.size * 1920)
                    or not np.isfinite(pcm).all()
                    or np.max(abs(pcm)) == 0
                ):
                    raise ValueError(f"Invalid PCM {pcm.shape}")
                duration = pcm.size / 48000
                row = dict(
                    item=i,
                    graph=variant,
                    reference_frames=prompt.shape[-1],
                    steps=len(profile.schedule),
                    run=run,
                    seconds=duration,
                    chunks=chunks,
                    gpt=decoded - start,
                    features=ready - decoded,
                    dit=dit,
                    sampler=sampled - ready,
                    vocoder=stop - sampled,
                    acoustic=stop - decoded,
                    total=stop - start,
                    acoustic_rtf=(stop - decoded) / duration,
                    rtf=(stop - start) / duration,
                )
                print(
                    " ".join(
                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                    ),
                    flush=True,
                )
                if run:
                    rows.append(row)
                if run == args.runs:
                    sf.write(args.output / f"{i}-{variant}.wav", pcm.ravel(), 48000, subtype="FLOAT")
                    if variant == "dit" and args.verify:
                        outputs.append((codes, phones, target, pred, pcm))
        with (args.output / "timings.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name in variants:
        group = [r for r in rows if r["graph"] == name]
        total = sum(r["seconds"] for r in group)
        print(
            name,
            "aggregate RTF",
            {
                k: sum(r[k] for r in group) / total
                for k in ["gpt", "features", "dit", "sampler", "vocoder", "acoustic", "total"]
            },
        )
    if args.verify:
        compare(args, spec, original_mel, ref_ids, outputs)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--ref", type=Path, default=Path("doc/audio/reference.wav"))
    parser.add_argument("--ref-text", type=Path, default=Path("doc/audio/reference.txt"))
    parser.add_argument("--frontend", type=Path, default=Path("target/release/examples/v5_inputs"))
    parser.add_argument("--bundle", type=Path, default=Path("models/gpt-sovits/V2Pro-quality"))
    parser.add_argument("--corpus", type=Path, default=Path("doc/benchmarks/v5-mandarin.txt"))
    parser.add_argument("--output", type=Path, default=Path("target/v5-turbo/benchmark"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--reference-frames",
        type=int,
        help="Override the acoustic prompt length for all profiles in 10 ms frames",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--verify", action="store_true", help="Compare FP32 output with official PyTorch"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--int8", action="store_true", help="Also benchmark dit_int8.onnx")
    group.add_argument(
        "--profiles", nargs="+", choices=list(PROFILES), help="Run only the listed profiles"
    )
    args = parser.parse_args()
    if args.verify and args.profiles and "dit" not in args.profiles:
        parser.error("--verify requires the dit profile")
    if args.profiles and len(set(args.profiles)) != len(args.profiles):
        parser.error("each profile must appear once")
    if args.runs < 1 or args.threads < 1:
        parser.error("runs and threads must be positive")
    if args.reference_frames is not None and not 1 <= args.reference_frames <= V5_REFERENCE_FRAMES:
        parser.error(f"reference-frames must be between 1 and {V5_REFERENCE_FRAMES}")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    command = [
        args.frontend,
        "--model-path",
        args.bundle,
        "--ref-audio",
        args.ref,
        "--ref-text",
        args.ref_text,
    ]
    with Popen(command, stdin=PIPE, stdout=PIPE, text=True, encoding="utf-8") as process:
        benchmark(args, process)


if __name__ == "__main__":
    main()

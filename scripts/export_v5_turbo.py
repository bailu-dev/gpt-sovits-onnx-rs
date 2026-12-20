"""Export V5 Turbo Quality and the graphs used for FP32 verification."""

import argparse
import shutil
from pathlib import Path

import onnx
import soundfile as sf
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from module.mel_processing import librosa_mel_fn, mel_spectrogram_torch, spectrogram_torch
from module.models import Generator, SynthesizerTrnV3
from module.models_v5 import V5_TOTAL_CHUNK_FRAMES

WEIGHTS = Path("gpt-sovits-upstream/GPT_SoVITS/pretrained_models/gsv-v5-pretrained")
OUTPUT = Path("target/v5-turbo/graphs")
QUALITY_DIR = Path("models/gpt-sovits/V5Turbo-quality")
QUALITY_GRAPHS = ("reference_audio", "features", "condition", "dit_int8", "vocoder_int8")
STEPS = 4


def reference(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio.mean(axis=1, keepdims=True).T.copy())
    wav = torchaudio.functional.resample(wav, rate, 32000)
    spec = spectrogram_torch(wav, 2048, 32000, 640, 2048)
    mel = mel_spectrogram_torch(wav, 1280, 100, 32000, 320, 1280, 0, None)
    return spec.numpy(), ((mel + 12) / 7 - 1).numpy()


def load_models(weights):
    ck = torch.load(weights / "s2Gv5turbo.pth", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    data = cfg["data"]
    model = SynthesizerTrnV3(
        data["filter_length"] // 2 + 1,
        cfg["train"]["segment_size"] // data["hop_length"],
        n_speakers=data["n_speakers"],
        **dict(cfg["model"], version="v5turbo", semantic_frame_rate="25hz"),
    )
    model.load_state_dict(ck["weight"], strict=True)
    vocoder = Generator(
        100,
        "1",
        [3, 7, 11],
        [[1, 3, 5]] * 3,
        [10, 6, 2, 2, 2],
        512,
        [20, 12, 4, 4, 4],
        gin_channels=0,
        is_bias=True,
    )
    vocoder.remove_weight_norm()
    vocoder.load_state_dict(torch.load(weights / "vocoder.pth", map_location="cpu", weights_only=True))
    return model.eval(), vocoder.eval()


class Reference(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.ref_enc

    def forward(self, spec):
        return self.encoder(spec[:, :704], torch.ones_like(spec[:, :1]))


class AudioReference(Reference):
    """Prepare both V5 reference inputs from mono 32 kHz audio in ONNX Runtime."""

    def __init__(self, model):
        super().__init__(model)
        self.register_buffer("speaker_window", torch.hann_window(2048))
        self.register_buffer("mel_window", torch.hann_window(1280))
        basis = librosa_mel_fn(sr=32000, n_fft=1280, n_mels=100)
        self.register_buffer("basis", torch.from_numpy(basis))

    @staticmethod
    def magnitude(audio, window, size, hop):
        pad = (size - hop) // 2
        padded = F.pad(audio.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spectrum = torch.stft(padded, size, hop, window=window, center=False, return_complex=False)
        return torch.sqrt(spectrum.square().sum(-1) + 1e-8)

    def forward(self, audio):
        spec = self.magnitude(audio, self.speaker_window, 2048, 640)
        magnitude = self.magnitude(audio, self.mel_window, 1280, 320)
        mel = torch.log(torch.clamp(self.basis @ magnitude, min=1e-5))
        return super().forward(spec), (mel + 12) / 7 - 1


class Features(nn.Module):
    """decode_encp with lengths taken from the tensors at runtime."""

    def __init__(self, model):
        super().__init__()
        self.quantizer = model.quantizer
        self.encoder = model.enc_p
        self.bridge = model.bridge
        self.wns = model.wns1

    def forward(self, codes, phones, ge):
        y = F.interpolate(self.quantizer.decode(codes), scale_factor=2, mode="nearest")
        y_len = torch._shape_as_tensor(y)[2:3]
        phone_len = torch._shape_as_tensor(phones)[1:2]
        z = self.encoder(y, y_len, phones, phone_len, ge)[0]
        z = F.interpolate(self.bridge(z), scale_factor=2, mode="nearest")
        return self.wns(z, y_len * 2, ge)[0]


class Condition(nn.Module):
    """Compute only the positive branch of the static Turbo conditioning."""

    def __init__(self, dit):
        super().__init__()
        self.text = dit.text_embed.text_blocks
        self.register_buffer("pos", dit.text_embed.freqs_cis[:V5_TOTAL_CHUNK_FRAMES])
        self.register_buffer("weight", dit.input_embed.proj.weight[:, 100:].contiguous())
        self.register_buffer("bias", dit.input_embed.proj.bias)

    def forward(self, features, prompt):
        text = self.text(features.transpose(1, 2) + self.pos[: features.size(2)])
        return F.linear(torch.cat([prompt.transpose(1, 2), text], dim=-1), self.weight, self.bias)


class Block(nn.Module):
    """Cache AdaLN outputs for the four fixed Turbo timesteps."""

    def __init__(self, block, times):
        super().__init__()
        ada = block.attn_norm
        self.register_buffer("table", torch.stack([ada.linear(ada.silu(t)) for t in times]))
        self.norm = ada.norm
        self.ff_norm = block.ff_norm
        self.ff = block.ff
        self.out = block.attn.to_out[0]
        layers = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
        self.register_buffer("weight", torch.cat([layer.weight for layer in layers]))
        self.register_buffer("bias", torch.cat([layer.bias for layer in layers]))

    @staticmethod
    def rotate(x, cos, sin):
        # Upstream rotates 64 channels before splitting into heads.
        first = x[..., :64]
        half = torch.stack((-first[..., 1::2], first[..., ::2]), dim=-1).flatten(-2)
        return torch.cat([first * cos + half * sin, x[..., 64:]], dim=-1)

    def forward(self, x, step, cos, sin):
        shift, scale, gate, shift2, scale2, gate2 = self.table[step].split(1024, -1)
        h = self.norm(x) * (1 + scale) + shift
        q, k, v = F.linear(h, self.weight, self.bias).split(1024, -1)
        q = self.rotate(q, cos, sin)
        k = self.rotate(k, cos, sin)
        q, k, v = [t.reshape(1, -1, 16, 64).transpose(1, 2) for t in (q, k, v)]
        h = F.scaled_dot_product_attention(q, k, v)
        x = x + gate * self.out(h.transpose(1, 2).reshape(1, -1, 1024))
        return x + gate2 * self.ff(self.ff_norm(x) * (1 + scale2) + shift2)


class Step(nn.Module):
    def __init__(self, dit):
        super().__init__()
        times = [dit.time_embed(torch.tensor([i / STEPS])) for i in range(STEPS)]
        self.register_buffer("weight", dit.input_embed.proj.weight[:, :100].contiguous())
        self.pos = dit.input_embed.conv_pos_embed
        freqs, scale = dit.rotary_embed.forward_from_seq_len(V5_TOTAL_CHUNK_FRAMES)
        if scale is not None and (torch.is_tensor(scale) or scale != 1):
            raise ValueError("Expected unscaled V5 rotary embedding")
        self.register_buffer("cos", freqs.cos().reshape(1, -1, 64))
        self.register_buffer("sin", freqs.sin().reshape(1, -1, 64))
        self.blocks = nn.ModuleList(Block(b, times) for b in dit.transformer_blocks)
        out = dit.norm_out
        self.register_buffer("table", torch.stack([out.linear(out.silu(t)) for t in times]))
        self.norm = out.norm
        self.proj = dit.proj_out

    def forward(self, noise, condition, step):
        x = F.linear(noise.transpose(1, 2), self.weight) + condition
        x = self.pos(x) + x
        cos, sin = self.cos[:, : x.size(1)], self.sin[:, : x.size(1)]
        for block in self.blocks:
            x = block(x, step, cos, sin)
        scale, shift = self.table[step].split(1024, -1)
        return self.proj(self.norm(x) * (1 + scale) + shift).transpose(1, 2)


def check_graph(path):
    model = onnx.load(path)
    custom = {n.domain for n in model.graph.node if n.domain not in ("", "ai.onnx")}
    if custom:
        raise ValueError(f"Unexpected operator domains in {path.name}: {custom}")
    onnx.checker.check_model(model)
    print(f"Checked {path.name}: {path.stat().st_size / 2**20:.2f} MiB", flush=True)


def export(module, path, inputs, output, axes):
    print("Exporting", path, flush=True)
    torch.onnx.export(
        module.eval(),
        tuple(inputs.values()),
        path,
        input_names=list(inputs),
        output_names=[output] if isinstance(output, str) else output,
        dynamic_axes=axes,
        opset_version=20,
        dynamo=False,
    )
    check_graph(path)


def quantize_dit(out):
    """Quantize static projection weights. Keep the two attention products per block in FP32."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    target = out / "dit_int8.onnx"
    quantize_dynamic(
        out / "dit.onnx",
        target,
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        extra_options={"MatMulConstBOnly": True},
    )
    check_graph(target)


def quantize_vocoder(out):
    """Use standard QDQ for the first three upsampling stages' residual convolutions."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class MelCalibration(CalibrationDataReader):
        def __init__(self):
            self.files = iter(("reference.wav", "english.wav", "mandarin.wav"))

        def get_next(self):
            name = next(self.files, None)
            if name is None:
                return None
            _, mel = reference(Path("doc/audio") / name)
            return {"mel": (mel[..., :128] + 1) * 7 - 12}

    model = onnx.shape_inference.infer_shapes(onnx.load(out / "vocoder.onnx"))
    prefixes = tuple(f"/resblocks.{i}/" for i in range(9))
    nodes = [n.name for n in model.graph.node if n.op_type == "Conv" and n.name.startswith(prefixes)]
    if len(nodes) != 54:
        raise ValueError(f"Expected 54 early residual convolutions, found {len(nodes)}")
    target = out / "vocoder_int8.onnx"
    quantize_static(
        model,
        target,
        MelCalibration(),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        nodes_to_quantize=nodes,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibration_providers=["CPUExecutionProvider"],
    )
    check_graph(target)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="All eight graphs for validation")
    parser.add_argument(
        "--quality-dir", type=Path, default=QUALITY_DIR,
        help="Five graphs for Rust V5 Turbo Quality (default: %(default)s)",
    )
    # Retain the flag used by the original experimental export commands.
    parser.add_argument("--int8", action="store_true", help="Already enabled for Quality")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.output
    if out.resolve() == args.quality_dir.resolve():
        parser.error("--quality-dir and --output must be different directories")
    out.mkdir(exist_ok=True, parents=True)
    model, vocoder = load_models(args.weights)
    dit = model.cfm.estimator
    export(
        vocoder,
        out / "vocoder.onnx",
        {"mel": torch.randn(1, 100, 32)},
        "audio",
        {"mel": {2: "frames"}, "audio": {2: "samples"}},
    )
    export(
        Reference(model),
        out / "reference.onnx",
        {"spec": torch.rand(1, 1025, 60)},
        "ge",
        {"spec": {2: "reference_frames"}},
    )
    export(
        AudioReference(model),
        out / "reference_audio.onnx",
        {"audio": torch.rand(1, 32000)},
        ["ge", "mel"],
        {"audio": {1: "samples"}, "mel": {2: "mel_frames"}},
    )
    export(
        Features(model),
        out / "features.onnx",
        {
            "codes": torch.zeros(1, 1, 25, dtype=torch.long),
            "phones": torch.ones(1, 15, dtype=torch.long),
            "ge": torch.rand(1, 512, 1),
        },
        "features",
        {"codes": {2: "tokens"}, "phones": {1: "phonemes"}, "features": {2: "frames"}},
    )
    export(
        Condition(dit),
        out / "condition.onnx",
        {"features": torch.rand(1, 512, 64), "prompt": torch.rand(1, 100, 64)},
        "condition",
        {"features": {2: "frames"}, "prompt": {2: "frames"}, "condition": {1: "frames"}},
    )
    export(
        Step(dit),
        out / "dit.onnx",
        {
            "noise": torch.randn(1, 100, 64),
            "condition": torch.rand(1, 64, 1024),
            "step": torch.tensor(0),
        },
        "velocity",
        {"noise": {2: "frames"}, "condition": {1: "frames"}, "velocity": {2: "frames"}},
    )
    quantize_dit(out)
    quantize_vocoder(out)

    args.quality_dir.mkdir(exist_ok=True, parents=True)
    for name in QUALITY_GRAPHS:
        shutil.copyfile(out / f"{name}.onnx", args.quality_dir / f"{name}.onnx")
    print(f"V5 Turbo Quality: {args.quality_dir} (use with V2Pro-quality)", flush=True)


if __name__ == "__main__":
    main()

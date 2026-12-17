import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from optimize_t2s_cpu import DATA, PREFILL, STEP, write_decoders
from pack_mobile import (
    DESCRIPTORS, VITS_DATA, VITS_GRAPHS, build, pack_constants, pack_graph,
    pack_shared_decoders, quantize_descriptors, share_vits,
)


def descriptor_model():
    tables = [
        np.array([[0, 0, 0, 0], [1, -3, 0.7, 2], [-1, 1, -0.25, 0]], np.float32),
        np.array([[1, 0, 2, 3], [-1, 1, 0, 2]], np.float32),
    ]
    nodes, inputs, outputs, weights = [], [], [], []
    for i, (key, data) in enumerate(zip(DESCRIPTORS, tables)):
        index, out = f"ids{i}", f"out{i}"
        weights.append(numpy_helper.from_array(data, key))
        inputs.append(helper.make_tensor_value_info(index, TensorProto.INT64, [None]))
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [None, 4]))
        nodes.append(helper.make_node("Gather", [key, index], [out]))
    graph = helper.make_graph(nodes, "lookups", inputs, outputs, weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])


class BundlePackingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def save(self, filename, **arrays):
        weights = [numpy_helper.from_array(data, name) for name, data in arrays.items()]
        outputs = [helper.make_tensor_value_info(w.name, w.data_type, w.dims) for w in weights]
        model = helper.make_model(helper.make_graph([], filename, [], outputs, weights))
        onnx.save(model, self.root / filename)

    def test_original_quality_keeps_g2pw_descriptors_exact(self):
        src = self.root / "g2pW.onnx"
        dst = self.root / "packed.onnx"
        onnx.save(descriptor_model(), src)
        pack_graph(src, dst, profile="quality-original")
        self.assertEqual(src.read_bytes(), dst.read_bytes())

    def test_mobile_text_requires_dynamic_projections_and_packs_descriptors_once(self):
        mobile = self.root / "mobile"
        mobile.mkdir()
        src, dst = mobile / "g2pW.onnx", self.root / "g2pW.onnx"
        model = descriptor_model()
        onnx.save(model, src)
        with self.assertRaisesRegex(ValueError, "dynamic INT8"):
            pack_graph(src, dst, profile="quality")
        model.graph.node.extend([
            helper.make_node("DynamicQuantizeLinear", ["out0"], ["q", "scale", "zero"]),
            helper.make_node("MatMulInteger", ["q", "q"], ["product"]),
        ])
        onnx.save(model, src)
        pack_graph(src, dst, profile="quality")
        weights = {w.name: w for w in onnx.load(dst).graph.initializer}
        for key in DESCRIPTORS:
            self.assertEqual(weights[key].data_type, TensorProto.INT8)
        again = self.root / "again.onnx"
        pack_graph(dst, again, profile="quality")
        self.assertEqual(again.read_bytes(), dst.read_bytes())

    def test_quality_build_converts_stream_and_selects_only_mobile_text(self):
        quality, mobile, output = (self.root / n for n in ("quality", "mobile", "packed"))
        quality.mkdir()
        mobile.mkdir()
        start = helper.make_tensor_value_info("stream_start_frame", TensorProto.INT64, [1])
        stream = helper.make_model(helper.make_graph([], "stream", [start], []))
        onnx.save(stream, quality / "vits.onnx")
        onnx.save(descriptor_model(), quality / "vits_ref.onnx")
        for name in ("bert.onnx", "g2pW.onnx", "t2s_encoder.onnx"):
            onnx.save(descriptor_model(), quality / name)
            model = descriptor_model()
            model.graph.node.extend([
                helper.make_node("DynamicQuantizeLinear", ["out0"], ["q", "scale", "zero"]),
                helper.make_node("MatMulInteger", ["q", "q"], ["product"]),
            ])
            onnx.save(model, mobile / name)
        with patch("optimize_streaming_cpu.incremental") as convert, patch("pack_mobile.validate_bundle"):
            build(quality, output, profile="quality")
        convert.assert_called_once()
        self.assertEqual((output / "bert.onnx").read_bytes(), (mobile / "bert.onnx").read_bytes())
        self.assertEqual((output / "t2s_encoder.onnx").read_bytes(), (quality / "t2s_encoder.onnx").read_bytes())
        weights = {w.name: w for w in onnx.load(output / "g2pW.onnx").graph.initializer}
        self.assertTrue(all(weights[key].data_type == TensorProto.INT8 for key in DESCRIPTORS))

    def test_packing_preserves_shared_matrices_and_transposes(self):
        exact = np.tile(np.array([0.25, 1.5, -1, 0], np.float32), (256, 256))
        other = exact.copy()
        other[0, 0] = 1.00001
        self.save(PREFILL, a=exact, b=other)
        self.save(STEP, x=exact.T, y=other)
        shared, packed = self.root / "shared", self.root / "packed"
        shared.mkdir()
        packed.mkdir()
        self.assertEqual(write_decoders(self.root, shared, simplify=False), 2)
        pack_shared_decoders(shared, packed)
        self.assertEqual((packed / DATA).stat().st_size, exact.nbytes // 2 + other.nbytes)
        for name in (PREFILL, STEP):
            onnx.checker.check_model(str(packed / name))
            expected = ReferenceEvaluator(onnx.load(self.root / name)).run(None, {})
            actual = ReferenceEvaluator(onnx.load(packed / name)).run(None, {})
            for x, y in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_vits_graphs_share_payloads_and_keep_local_shapes(self):
        whole, stream, ref, condition = VITS_GRAPHS
        first = np.arange(256, dtype=np.float32)
        second = np.arange(16384, dtype=np.float32)
        self.save(whole, a=first, b=second)
        self.save(stream, renamed=first.reshape(16, 16), unique=first + 1)
        self.save(ref, vector=second, distinct_type=first.view(np.int32))
        self.save(condition, cond=first.reshape(1, 256))
        originals = {f: onnx.load(self.root / f) for f in VITS_GRAPHS}
        self.assertEqual(share_vits(self.root), 2)
        for filename, original in originals.items():
            restored = onnx.load(self.root / filename)
            for actual, expected in zip(restored.graph.initializer, original.graph.initializer, strict=True):
                self.assertEqual(actual.name, expected.name)
                self.assertEqual(actual.dims, expected.dims)
                self.assertEqual(actual.data_type, expected.data_type)
                self.assertEqual(actual.raw_data, expected.raw_data)

        def locations(filename):
            model = onnx.load(self.root / filename, load_external_data=False)
            return {w.name: {v.key: v.value for v in w.external_data} for w in model.graph.initializer}

        self.assertEqual(locations(whole)["a"], locations(stream)["renamed"])
        self.assertEqual(locations(whole)["a"], locations(condition)["cond"])
        self.assertEqual(locations(whole)["b"], locations(ref)["vector"])
        self.assertEqual(locations(whole)["a"]["location"], VITS_DATA)
        self.assertEqual(int(locations(whole)["b"]["offset"]) % 16384, 0)
        self.assertFalse(locations(stream)["unique"])
        self.assertFalse(locations(ref)["distinct_type"])

    def test_no_cross_graph_match_keeps_streaming_bundle_inline(self):
        values = np.arange(512, dtype=np.float32)
        self.save("vits.onnx", x=values, y=values)
        self.save("vits_ref.onnx", x=values + 1)
        self.save("t2s_fs_decoder.onnx", other=values)
        self.assertEqual(share_vits(self.root), 0)
        self.assertFalse((self.root / VITS_DATA).exists())


class PackMobileTests(unittest.TestCase):
    def test_independent_indices_repeats_and_zero_rows(self):
        model = descriptor_model()
        ids = {"ids0": np.array([1, 2, 0, 1]), "ids1": np.array([0, 1, 1, 0])}
        expected = ReferenceEvaluator(model).run(None, ids)
        quantize_descriptors(model.graph)
        onnx.checker.check_model(model)
        weights = {t.name: t for t in model.graph.initializer}
        actual = ReferenceEvaluator(model).run(None, ids)
        for name, ref, result in zip(DESCRIPTORS, expected, actual):
            self.assertEqual(weights[name].data_type, TensorProto.INT8)
            self.assertEqual(weights[name].dims[1], ref.shape[1])
            limit = np.max(np.abs(ref), axis=1, keepdims=True) / 254 + 1e-6
            self.assertTrue((np.abs(result - ref) <= limit).all())
        np.testing.assert_array_equal(actual[0][2], np.zeros(4))

    def test_wrong_gather_axis(self):
        model = descriptor_model()
        model.graph.node[0].attribute.append(helper.make_attribute("axis", 1))
        with self.assertRaisesRegex(ValueError, "row lookup"):
            quantize_descriptors(model.graph)

    def test_fp16_requires_byte_exact_round_trip(self):
        exact = np.tile(np.array([-0.0, 1.5, -0.25, 65504], np.float32), 4096)
        lossy = exact.copy()
        lossy[0] = 1.00001
        graph = helper.make_graph(
            [], "storage", [],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, [exact.size])
             for name in ("exact", "lossy")],
            [numpy_helper.from_array(exact, "exact"), numpy_helper.from_array(lossy, "lossy")],
        )
        self.assertEqual(pack_constants(graph), 1)
        self.assertEqual(graph.initializer[0].data_type, TensorProto.FLOAT16)
        self.assertEqual(graph.initializer[1].data_type, TensorProto.FLOAT)
        model = helper.make_model(graph)
        onnx.checker.check_model(model)
        restored = ReferenceEvaluator(model).run(None, {})
        self.assertEqual(restored[0].tobytes(), exact.tobytes())
        self.assertEqual(restored[1].tobytes(), lossy.tobytes())

    def test_failed_build_leaves_input_and_destination_intact(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "src"
            source.mkdir()
            original = descriptor_model().SerializeToString()
            (source / "g2pW.onnx").write_bytes(original)
            target = Path(folder) / "target"
            with self.assertRaisesRegex(ValueError, "missing model"):
                build(source, target)
            self.assertFalse(target.exists())
            self.assertEqual((source / "g2pW.onnx").read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "outside"):
                build(source, source / "subdir")


if __name__ == "__main__":
    unittest.main()

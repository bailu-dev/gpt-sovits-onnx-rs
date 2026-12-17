from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from optimize_streaming_cpu import optimize_text, prepare_text


def projection(bias=True):
    # Two columns, two blocks per column, partial final block.
    packed = np.arange(96, 160, dtype=np.uint8).reshape(2, 2, 16)
    scales = np.array([[0.5, -1], [2, 0.25]], dtype=np.float32)
    params = {"q": packed, "s": scales}
    inputs = ["x", "q", "s"]
    if bias:
        params["bias"] = np.array([1, -2], dtype=np.float32)
        inputs.extend(["", "", "bias"])
    node = helper.make_node(
        "MatMulNBits", inputs, ["y"], name="projection", domain="com.microsoft",
        K=17, N=2, block_size=16, bits=8, accuracy_level=1,
    )
    graph = helper.make_graph(
        [node], "projection",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, None, 17])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, None, 2])],
        [numpy_helper.from_array(value, name) for name, value in params.items()],
    )
    return helper.make_model(graph, opset_imports=[
        helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1),
    ])


class StreamingCpuTests(unittest.TestCase):
    def test_incremental_preserves_quality_graphs_and_fp32_remains_available(self):
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder)
            files = [bundle / name for name in ("bert.onnx", "g2pW.onnx")]
            original = projection().SerializeToString()
            for file in files:
                file.write_bytes(original)
            prepare_text(bundle, "incremental")
            for file in files:
                self.assertEqual(file.read_bytes(), original)
            prepare_text(bundle, "incremental-fp32")
            for file in files:
                self.assertEqual(onnx.load(file).graph.node[0].op_type, "MatMul")

    def test_expanded_matches_block_arithmetic(self):
        for bias in (True, False):
            with self.subTest(bias=bias):
                model = projection(bias)
                self.assertEqual(optimize_text(model, expand=True), 1)
                onnx.checker.check_model(model)
                x = np.eye(17, dtype=np.float32)[None]
                y, = ReferenceEvaluator(model).run(None, {"x": x})
                expected = np.column_stack([np.arange(-32, -16) * 0.5, np.arange(16) * 2])
                expected = np.vstack([expected, [16, 4]])
                if bias:
                    expected += [1, -2]
                np.testing.assert_array_equal(y[0], expected)
                self.assertFalse({"q", "s"} & {w.name for w in model.graph.initializer})

    def test_mixed_retains_packed_text_weights(self):
        model = projection()
        before = list(model.graph.initializer)
        optimize_text(model, expand=False)
        node = model.graph.node[0]
        self.assertEqual(node.op_type, "MatMulNBits")
        self.assertEqual(next(a.i for a in node.attribute if a.name == "accuracy_level"), 4)
        self.assertEqual(before, list(model.graph.initializer))

    def test_explicit_zero_point_needs_a_different_layout(self):
        model = projection()
        model.graph.node[0].input[3] = "zero_point"
        with self.assertRaisesRegex(ValueError, "symmetric Q8"):
            optimize_text(model, expand=True)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from optimize_t2s_cpu import DATA, PREFILL, STEP, build, simplify_prefill


class T2sCpuTests(unittest.TestCase):
    def test_weights_roundtrip_with_transpose_and_distinct_matrix(self):
        a = np.arange(256 * 1024, dtype=np.float32).reshape(256, 1024)
        b = a + 1
        c = a + 2

        def save(path, values):
            nodes = [h.make_node("Identity", [name], [name + "_out"]) for name in values]
            outputs = [h.make_tensor_value_info(name + "_out", 1, v.shape)
                       for name, v in values.items()]
            graph = h.make_graph(nodes, "weights", [], outputs,
                                 [nh.from_array(v, name) for name, v in values.items()])
            onnx.save(h.make_model(graph), path)

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "base", Path(tmp) / "shared"
            src.mkdir()
            save(src / PREFILL, {"a": a, "b": b})
            save(src / STEP, {"x": a.T, "y": b, "z": c})
            self.assertEqual(build(src, dst, simplify=False), 2)
            self.assertEqual((dst / DATA).stat().st_size, a.nbytes + b.nbytes)
            from onnx.reference import ReferenceEvaluator
            for name in (PREFILL, STEP):
                expected = ReferenceEvaluator(onnx.load(src / name)).run(None, {})
                actual = ReferenceEvaluator(onnx.load(dst / name)).run(None, {})
                for x, y in zip(expected, actual, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_prefill_checks_the_attention_mask(self):
        nodes = []

        def add(op, args, out):
            nodes.append(h.make_node(op, args, [out], name=out))

        add("Unsqueeze", ["pos", "one"], "q")
        add("Unsqueeze", ["pos", "zero"], "k")
        add("GreaterOrEqual", ["k", "length"], "ge")
        add("Less", ["q", "length"], "lt")
        add("Greater", ["k", "q"], "gt")
        add("Or", ["lt", "gt"], "either")
        add("And", ["ge", "either"], "mask")
        add("Where", ["mask", "neg_inf", "zero"], "bias")
        for i in range(24):
            scope = f"/h/layers.{i}/self_attn/"
            add("Add", ["scores", "bias"], scope + "sum")
            add("Softmax", [scope + "sum"], scope + "p")
            add("IsNaN", [scope + "p"], scope + "nan")
            add("Where", [scope + "nan", "zero", scope + "p"], scope + "Where_1")
            add("Identity", [scope + "Where_1"], scope + "out")
        weights = [nh.from_array(np.array([value]), name)
                   for name, value in [("one", 1), ("zero", 0), ("neg_inf", -np.inf)]]
        graph = h.make_graph(nodes, "prefill", [], [], weights)
        graph.node[4].op_type = "GreaterOrEqual"
        with self.assertRaises(ValueError):
            simplify_prefill(graph)
        graph.node[4].op_type = "Greater"
        inverted = h.make_graph(nodes, "inverted", [], [], weights)
        inverted.node.insert(7, h.make_node("Not", ["mask"], ["visible"]))
        inverted.node[8].input[0] = "visible"
        with self.assertRaises(ValueError):
            simplify_prefill(inverted)
        inverted.node[8].input[:] = ["visible", "zero", "neg_inf"]
        simplify_prefill(inverted)
        self.assertFalse(any(n.op_type == "IsNaN" for n in inverted.node))
        simplify_prefill(graph)
        self.assertEqual(sum(n.op_type == "Where" for n in graph.node), 1)
        self.assertTrue(all(n.input[0].endswith("/p") for n in graph.node if n.op_type == "Identity"))


if __name__ == "__main__":
    unittest.main()

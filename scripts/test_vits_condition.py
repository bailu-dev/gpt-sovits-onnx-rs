import unittest

from onnx import TensorProto as T, helper as h

from validate_bundle import validate_condition
from vits_condition import condition_boundary, split_condition


def tensor(name, dtype, shape):
    return h.make_tensor_value_info(name, dtype, shape)


def fixture():
    ge = tensor("ge", T.FLOAT, [1, 1024, 1])
    inputs = [
        ge, tensor("text_seq", T.INT64, [1, "text_length"]),
        tensor("pred_semantic", T.INT64, [1, 1, "tokens"]),
        tensor("stream_start_frame", T.INT64, [1]),
        tensor("stream_trim_frames", T.INT64, [2]),
    ]
    nodes = [h.make_node("Cast", ["text_seq"], ["text"], to=T.FLOAT),
             h.make_node("Cast", ["pred_semantic"], ["tokens"], to=T.FLOAT)]
    for i in range(19):
        nodes.append(h.make_node("Identity", ["ge"], [f"speaker_{i}"]))
    nodes.append(h.make_node("RandomNormalLike", ["speaker_0"], ["noise"]))
    nodes.append(h.make_node("Sum", ["tokens", "text", "noise",
                                      *(f"speaker_{i}" for i in range(19))], ["audio"]))
    graph = h.make_graph(nodes, "decoder", inputs, [tensor("audio", T.FLOAT, [1, 1024, "tokens"])])
    ref = h.make_graph([], "ref", [tensor("ref_audio", T.FLOAT, [1, "samples"]),
                                    tensor("sv_emb", T.FLOAT, [1, 20480])], [ge])
    return h.make_model(ref), h.make_model(graph)


class ConditionTests(unittest.TestCase):
    def test_mobile_caches_features_without_adding_window_trimming(self):
        ref, model = fixture()
        del model.graph.input[-1]
        condition, decoder = split_condition(model)
        validate_condition(ref, condition, decoder)
        self.assertEqual(len(condition.graph.output), 20)
        self.assertEqual({v.name for v in decoder.graph.input},
                         {"pred_semantic", "stream_start_frame", *(v.name for v in condition.graph.output)})
        self.assertIn("RandomNormalLike", [n.op_type for n in decoder.graph.node])
        decoder.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 2
        with self.assertRaisesRegex(ValueError, "stream_start_frame"):
            validate_condition(ref, condition, decoder)

    def test_streaming_offset_is_required(self):
        _, model = fixture()
        del model.graph.input[3]
        with self.assertRaisesRegex(ValueError, "streaming VITS"):
            split_condition(model)

    def test_random_and_semantic_nodes_stay_in_the_renderer(self):
        ref, model = fixture()
        self.assertEqual(set(condition_boundary(model.graph)),
                         {"text", *(f"speaker_{i}" for i in range(19))})
        condition, decoder = split_condition(model)
        validate_condition(ref, condition, decoder)
        self.assertIn("RandomNormalLike", [n.op_type for n in decoder.graph.node])
        self.assertEqual({v.name for v in condition.graph.input}, {"text_seq", "ge"})
        self.assertEqual(len(condition.graph.output), 20)

    def test_reject_mismatched_tensor_and_trim_shape(self):
        for name in ("vits_cond_text", "stream_trim_frames"):
            ref, model = fixture()
            condition, decoder = split_condition(model)
            value = next(v for v in decoder.graph.input if v.name == name)
            value.type.tensor_type.shape.dim[0].dim_value = 42
            with self.assertRaises(ValueError):
                validate_condition(ref, condition, decoder)

    def test_reject_unexpected_dependency(self):
        _, model = fixture()
        model.graph.node[3].input[0] = "tokens"
        with self.assertRaisesRegex(ValueError, "conditioning tensors"):
            split_condition(model)


if __name__ == "__main__":
    unittest.main()

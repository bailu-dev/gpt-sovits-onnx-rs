"""Split per-sentence conditioning from a streaming v2Pro decoder."""

import onnx
from onnx import TensorProto, helper

CONDITION = "vits_condition.onnx"
PREFIX = "vits_cond_"


def dynamic_inputs(graph):
    inputs = ["pred_semantic", "stream_start_frame"]
    if any(v.name == "stream_trim_frames" for v in graph.input):
        inputs.append("stream_trim_frames")
    return inputs


def condition_boundary(graph):
    # Follow data dependencies, including shape operations. A noise draw belongs
    # to the step graph even if its shape is constant.
    fixed = {w.name for w in graph.initializer} | {""}
    sentence = {"text_seq", "ge"}
    consumed = set()
    for node in graph.node:
        inputs = set(node.input)
        if node.op_type.startswith("Random"):
            consumed.update(inputs)
        elif inputs <= fixed:
            fixed.update(node.output)
        elif inputs <= fixed | sentence:
            sentence.update(node.output)
        else:
            consumed.update(inputs)
    return sorted(sentence & consumed)


def split_condition(model):
    graph = model.graph
    dynamic = dynamic_inputs(graph)
    if {v.name for v in graph.input} != {"text_seq", "ge", *dynamic}:
        raise ValueError("expected streaming VITS with split speaker features")
    boundary = condition_boundary(graph)
    if len(boundary) != 20 or {"text_seq", "ge"}.intersection(boundary):
        raise ValueError("expected the 20 v2Pro sentence conditioning tensors")

    # Preserve the decoder's actual graph. Only infer types for the new edges.
    inferred = onnx.shape_inference.infer_shapes(model)
    info = {v.name: v for v in inferred.graph.value_info}
    rename = {name: PREFIX + name.lstrip("/") for name in boundary}
    for node in graph.node:
        for values in (node.input, node.output):
            for i, name in enumerate(values):
                if name in rename:
                    values[i] = rename[name]
    del graph.value_info[:]
    for name, target in rename.items():
        value = info[name]
        if name == "/vq_model/Transpose_2_output_0":
            # Shape inference loses the rank at the speaker projection fusion.
            value = helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 512, 1])
        if value.type.tensor_type.elem_type != TensorProto.FLOAT or not value.type.tensor_type.HasField("shape"):
            raise ValueError(f"unknown VITS conditioning type for {name}")
        value.name = target
        graph.value_info.append(value)
    extractor = onnx.utils.Extractor(model)
    outputs = list(rename.values())
    condition = extractor.extract_model(["text_seq", "ge"], outputs)
    decoder = extractor.extract_model([*dynamic, *outputs], ["audio"])
    for part in (condition, decoder):
        onnx.checker.check_model(part)
    return condition, decoder

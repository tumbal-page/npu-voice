#!/usr/bin/env python3
import argparse
import copy
import json
import tempfile
import zipfile
from pathlib import Path

import onnx


def quantized_consumer(model, tensor_name):
    consumers = [
        node
        for node in model.graph.node
        if node.op_type == "DequantizeLinear" and node.input[0] == tensor_name
    ]
    if len(consumers) != 1:
        raise ValueError(f"Expected one DequantizeLinear for {tensor_name}")
    return consumers[0]


def quantized_producer(model, tensor_name):
    producers = [
        node
        for node in model.graph.node
        if node.op_type == "QuantizeLinear" and node.output[0] == tensor_name
    ]
    if len(producers) != 1:
        raise ValueError(f"Expected one QuantizeLinear for {tensor_name}")
    return producers[0]


def unroll(model, frames):
    if frames < 1:
        raise ValueError("Unroll frame count must be positive")
    if frames == 1:
        return model

    result = onnx.ModelProto()
    result.CopyFrom(model)
    del result.graph.input[:]
    del result.graph.output[:]
    del result.graph.node[:]
    initializer_names = {tensor.name for tensor in model.graph.initializer}
    base_inputs = {value.name: value for value in model.graph.input}
    base_outputs = {value.name: value for value in model.graph.output}

    for frame in range(frames):
        audio = result.graph.input.add()
        audio.CopyFrom(base_inputs["audio_chunk"])
        audio.name = f"audio_chunk_{frame}"
        output = result.graph.output.add()
        output.CopyFrom(base_outputs["speech_prob"])
        output.name = f"speech_prob_{frame}"
    for name in ("state", "context"):
        result.graph.input.add().CopyFrom(base_inputs[name])
    for name in ("state_out", "context_out"):
        result.graph.output.add().CopyFrom(base_outputs[name])

    for frame in range(frames):
        mapping = {
            "audio_chunk": f"audio_chunk_{frame}",
            "state": "state" if frame == 0 else f"state_{frame - 1}_out",
            "context": "context" if frame == 0 else f"context_{frame - 1}_out",
            "speech_prob": f"speech_prob_{frame}",
            "state_out": "state_out" if frame == frames - 1 else f"state_{frame}_out_raw",
            "context_out": "context_out" if frame == frames - 1 else f"context_{frame}_out_raw",
        }

        def renamed(name):
            if not name or name in initializer_names:
                return name
            return mapping.get(name, f"frame_{frame}__{name}")

        for original in model.graph.node:
            node = result.graph.node.add()
            node.CopyFrom(original)
            node.name = f"frame_{frame}__{original.name}"
            for index, name in enumerate(node.input):
                node.input[index] = renamed(name)
            for index, name in enumerate(node.output):
                node.output[index] = renamed(name)
        if frame < frames - 1:
            for name in ("state", "context"):
                raw = f"{name}_{frame}_out_raw"
                negated = f"{name}_{frame}_out_negated"
                output = f"{name}_{frame}_out"
                result.graph.node.add().CopyFrom(onnx.helper.make_node(
                    "Neg", [raw], [negated], name=f"frame_{frame}__{name}_boundary_neg_1"
                ))
                result.graph.node.add().CopyFrom(onnx.helper.make_node(
                    "Neg", [negated], [output], name=f"frame_{frame}__{name}_boundary_neg_2"
                ))

    onnx.checker.check_model(result)
    return result


def convert(model, frames):
    converted = copy.deepcopy(model)
    input_nodes = []
    output_nodes = []

    for value_info in converted.graph.input:
        consumer = quantized_consumer(converted, value_info.name)
        float_name = value_info.name
        quantized_name = float_name + "__uint16"
        consumer.input[0] = quantized_name
        value_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        input_nodes.append(
            onnx.helper.make_node(
                "QuantizeLinear",
                [float_name, consumer.input[1], consumer.input[2]],
                [quantized_name],
                name="float_io__" + float_name + "_q",
            )
        )

    for value_info in converted.graph.output:
        producer = quantized_producer(converted, value_info.name)
        float_name = value_info.name
        quantized_name = float_name + "__uint16"
        producer.output[0] = quantized_name
        value_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        output_nodes.append(
            onnx.helper.make_node(
                "DequantizeLinear",
                [quantized_name, producer.input[1], producer.input[2]],
                [float_name],
                name="float_io__" + float_name + "_dq",
            )
        )

    original_nodes = list(converted.graph.node)
    del converted.graph.node[:]
    converted.graph.node.extend(input_nodes)
    converted.graph.node.extend(original_nodes)
    converted.graph.node.extend(output_nodes)
    onnx.checker.check_model(converted)
    return unroll(converted, frames)


def convert_int16_io(model):
    converted = copy.deepcopy(model)
    input_nodes = []
    output_nodes = []
    original_nodes = list(converted.graph.node)

    for value_info in converted.graph.input:
        int16_name = value_info.name
        uint16_name = int16_name + "__uint16"
        for node in original_nodes:
            for index, name in enumerate(node.input):
                if name == int16_name:
                    node.input[index] = uint16_name
        value_info.type.tensor_type.elem_type = onnx.TensorProto.INT16
        input_nodes.append(
            onnx.helper.make_node(
                "Cast",
                [int16_name],
                [uint16_name],
                to=onnx.TensorProto.UINT16,
                name="int16_io__" + int16_name + "_cast",
            )
        )

    for value_info in converted.graph.output:
        int16_name = value_info.name
        uint16_name = int16_name + "__uint16"
        for node in original_nodes:
            for index, name in enumerate(node.output):
                if name == int16_name:
                    node.output[index] = uint16_name
        value_info.type.tensor_type.elem_type = onnx.TensorProto.INT16
        output_nodes.append(
            onnx.helper.make_node(
                "Cast",
                [uint16_name],
                [int16_name],
                to=onnx.TensorProto.INT16,
                name="int16_io__" + int16_name + "_cast",
            )
        )

    del converted.graph.node[:]
    converted.graph.node.extend(input_nodes)
    converted.graph.node.extend(original_nodes)
    converted.graph.node.extend(output_nodes)
    onnx.checker.check_model(converted)
    return converted


def convert_package(source, destination, frames, io_type):
    with tempfile.TemporaryDirectory(prefix="silero-float-io-") as temporary:
        work = Path(temporary)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(work)
        model_paths = list(work.glob("*/silero_vad_onnx/silero_vad.onnx"))
        metadata_paths = list(work.glob("*/metadata.json"))
        if len(model_paths) != 1 or len(metadata_paths) != 1:
            raise ValueError("Unexpected Silero package layout")
        model_path = model_paths[0]
        metadata_path = metadata_paths[0]
        model = onnx.load(model_path)
        if io_type == "int16":
            if frames != 1:
                raise ValueError("INT16 I/O does not support unrolling")
            converted = convert_int16_io(model)
        else:
            converted = convert(model, frames)
        data_path = model_path.with_suffix(".data")
        data_path.unlink()
        onnx.save_model(
            converted,
            model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_path.name,
            size_threshold=1024,
            convert_attribute=True,
        )

        metadata = json.loads(metadata_path.read_text())
        model_file = metadata["model_files"][0]
        if io_type == "int16":
            metadata["precision"] = "PRECISION_W8A16_MIXED_INT16_INT16_IO"
            metadata["int16_io_conversion"] = {
                "source": "Qualcomm AI Hub Silero-VAD 0.68.0 W8A16 mixed INT16",
                "quantization_location": "unchanged_original_graph"
            }
            for group in ("inputs", "outputs"):
                for tensor in model_file[group]:
                    tensor["dtype"] = "DTYPE_INT16"
        else:
            metadata["precision"] = "PRECISION_W8A16_MIXED_INT16_FLOAT_IO"
            metadata["float_io_conversion"] = {
                "source": "Qualcomm AI Hub Silero-VAD 0.68.0 W8A16 mixed INT16",
                "quantization_location": "inside_onnx_graph",
                "unroll_frames": frames
            }
            for group, values in (("inputs", converted.graph.input), ("outputs", converted.graph.output)):
                model_file[group] = [
                    {
                        "name": value.name,
                        "shape": [dimension.dim_value for dimension in value.type.tensor_type.shape.dim],
                        "dtype": "DTYPE_FLOAT",
                        "io_type": "IO_TYPE_TENSOR"
                    }
                    for value in values
                ]
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(work.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(work).as_posix())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--unroll", type=int, default=1)
    parser.add_argument("--io-type", choices=("float", "int16"), default="float")
    args = parser.parse_args()
    convert_package(args.source, args.destination, args.unroll, args.io_type)


if __name__ == "__main__":
    main()

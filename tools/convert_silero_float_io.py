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


def convert(model):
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
    return converted


def convert_package(source, destination):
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
        converted = convert(model)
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
        metadata["precision"] = "PRECISION_W8A16_MIXED_INT16_FLOAT_IO"
        metadata["float_io_conversion"] = {
            "source": "Qualcomm AI Hub Silero-VAD 0.68.0 W8A16 mixed INT16",
            "quantization_location": "inside_onnx_graph"
        }
        for model_file in metadata["model_files"]:
            for group in ("inputs", "outputs"):
                for tensor in model_file[group]:
                    tensor["dtype"] = "DTYPE_FLOAT"
                    tensor.pop("quantization_parameters", None)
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
    args = parser.parse_args()
    convert_package(args.source, args.destination)


if __name__ == "__main__":
    main()

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import onnx


def convert_boundaries(model):
    graph = model.graph
    original_nodes = list(graph.node)
    input_casts = []
    output_casts = []
    converted = {"inputs": [], "outputs": []}

    for value in graph.input:
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.UINT16:
            continue
        cast_output = value.name + "_uint16"
        for node in original_nodes:
            for index, name in enumerate(node.input):
                if name == value.name:
                    node.input[index] = cast_output
        tensor.elem_type = onnx.TensorProto.INT16
        input_casts.append(onnx.helper.make_node(
            "Cast", [value.name], [cast_output], to=onnx.TensorProto.UINT16,
            name="int16_io__" + value.name + "_input"
        ))
        converted["inputs"].append(value.name)

    for value in graph.output:
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.UINT16:
            continue
        cast_input = value.name + "_int16"
        for node in original_nodes:
            for index, name in enumerate(node.output):
                if name == value.name:
                    node.output[index] = cast_input
        tensor.elem_type = onnx.TensorProto.INT16
        output_casts.append(onnx.helper.make_node(
            "Cast", [cast_input], [value.name], to=onnx.TensorProto.INT16,
            name="int16_io__" + value.name + "_output"
        ))
        converted["outputs"].append(value.name)

    del graph.node[:]
    graph.node.extend(input_casts)
    graph.node.extend(original_nodes)
    graph.node.extend(output_casts)
    if not any(item.domain == "com.microsoft" for item in model.opset_import):
        model.opset_import.add(domain="com.microsoft", version=1)
    onnx.checker.check_model(model)
    return converted


def convert_package(source, destination):
    with tempfile.TemporaryDirectory(prefix="whisper-int16-io-") as temporary:
        work = Path(temporary)
        with zipfile.ZipFile(source) as archive:
            archive.extractall(work)
        roots = [path for path in work.iterdir() if path.is_dir()]
        if len(roots) != 1:
            raise ValueError("Unexpected Whisper package layout")
        root = roots[0]
        metadata_path = root / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        conversion = {}

        for filename in ("encoder.onnx", "decoder.onnx"):
            model_path = root / filename
            model = onnx.load(model_path, load_external_data=False)
            conversion[filename] = convert_boundaries(model)
            onnx.save_model(model, model_path, save_as_external_data=False)
            tensors = metadata["model_files"][filename]
            for group in ("inputs", "outputs"):
                converted_names = set(conversion[filename][group])
                for name in converted_names:
                    tensors[group][name]["dtype"] = "int16"

        metadata["int16_io_conversion"] = {
            "scope": "public_uint16_epcontext_boundaries_only",
            "qnn_context_binaries_changed": False,
            "tensors": conversion
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in sorted(work.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(work).as_posix())
        print(json.dumps(conversion, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert_package(args.source, args.destination)


if __name__ == "__main__":
    main()

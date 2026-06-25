"""YOLO model conversion command helpers.

The Q6A NPU path depends on Qualcomm QAIRT/QNN tools. This module keeps model
export and conversion commands in one place so apps and docs can reference the
same interface. By default it prints a dry-run plan instead of running tools.
"""

import argparse
import json
import os
import shlex
from dataclasses import asdict, dataclass
from typing import List


@dataclass
class YoloModelConvertSpec:
    source: str
    output_dir: str = "models/export"
    imgsz: int = 640
    onnx_name: str = ""
    input_name: str = "images"
    input_layout: str = "NHWC"
    opset: int = 12
    simplify: bool = True
    qnn_sdk_root: str = ""
    qnn_target: str = "linux-aarch64"
    quant: str = "fp16"


def _q(text):
    return shlex.quote(str(text))


def _path_q(text):
    text = str(text)
    if text.startswith("${"):
        return text
    return shlex.quote(text)


def build_ultralytics_export_command(spec: YoloModelConvertSpec) -> str:
    """Build an Ultralytics PT-to-ONNX export command."""
    simplify = "True" if spec.simplify else "False"
    return (
        "yolo export "
        f"model={_q(spec.source)} "
        "format=onnx "
        f"imgsz={int(spec.imgsz)} "
        f"opset={int(spec.opset)} "
        f"simplify={simplify}"
    )


def expected_onnx_path(spec: YoloModelConvertSpec) -> str:
    if spec.onnx_name:
        return os.path.join(spec.output_dir, spec.onnx_name)
    base = os.path.splitext(os.path.basename(spec.source))[0]
    return os.path.join(spec.output_dir, base + ".onnx")


def build_qnn_conversion_commands(spec: YoloModelConvertSpec) -> List[str]:
    """Build QAIRT/QNN conversion command templates for an ONNX model.

    The exact converter flags can vary by SDK version and model output. Keep
    these commands as a starting point and verify with the vendor README under
    npu/ai-engine-direct-helper/tools/convert/onnx2bin/.
    """
    qnn = spec.qnn_sdk_root or "${QNN_SDK_ROOT}"
    onnx = expected_onnx_path(spec)
    model_name = os.path.splitext(os.path.basename(onnx))[0]
    input_dim = f"1,{spec.imgsz},{spec.imgsz},3"
    if spec.input_layout.upper() == "NCHW":
        input_dim = f"1,3,{spec.imgsz},{spec.imgsz}"

    cpp = os.path.join(spec.output_dir, model_name + ".cpp")
    bin_name = model_name + ".bin"
    out_dir = os.path.join(spec.output_dir, "qnn_output")
    act_bits = "16" if spec.quant == "fp16" else "8"
    weight_bits = "16" if spec.quant == "fp16" else "8"

    return [
        (
            f"python {_path_q(qnn + '/bin/x86_64-linux-clang/qnn-onnx-converter')} "
            f"--input_network {_q(onnx)} "
            f"--input_dim {spec.input_name} {input_dim} "
            f"--output_path {_q(cpp)} "
            f"--act_bitwidth {act_bits} "
            f"--weights_bitwidth {weight_bits}"
        ),
        (
            f"{_path_q(qnn + '/bin/x86_64-linux-clang/qnn-model-lib-generator')} "
            f"-c {_q(cpp)} "
            f"-b {_q(bin_name)} "
            f"-o {_q(out_dir)} "
            "-t aarch64-oe-linux-gcc11.2"
        ),
        (
            f"{_path_q(qnn + '/bin/x86_64-linux-clang/qnn-context-binary-generator')} "
            "--backend libQnnHtp.so "
            f"--model {_q(os.path.join(out_dir, 'aarch64-oe-linux-gcc11.2', 'lib' + model_name + '.so'))} "
            f"--output_dir {_q(out_dir)} "
            f"--binary_file {_q(model_name + '_' + spec.quant + '_htp')}"
        ),
    ]


def build_conversion_plan(spec: YoloModelConvertSpec):
    """Return a serializable conversion plan."""
    return {
        "spec": asdict(spec),
        "steps": [
            {
                "name": "export_onnx",
                "command": build_ultralytics_export_command(spec),
                "note": "Run in the Python environment with ultralytics installed.",
            },
            {
                "name": "qnn_convert",
                "commands": build_qnn_conversion_commands(spec),
                "note": "Template commands; verify SDK paths and model IO names.",
            },
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Print YOLO conversion commands")
    parser.add_argument("--source", required=True, help="source .pt or .onnx model")
    parser.add_argument("--output-dir", default="models/export")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--onnx-name", default="")
    parser.add_argument("--input-name", default="images")
    parser.add_argument("--input-layout", default="NHWC", choices=["NHWC", "NCHW"])
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--qnn-sdk-root", default=os.environ.get("QNN_SDK_ROOT", ""))
    parser.add_argument("--quant", default="fp16", choices=["fp16", "w8a8"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    spec = YoloModelConvertSpec(
        source=args.source,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        onnx_name=args.onnx_name,
        input_name=args.input_name,
        input_layout=args.input_layout,
        opset=args.opset,
        simplify=not args.no_simplify,
        qnn_sdk_root=args.qnn_sdk_root,
        quant=args.quant,
    )
    plan = build_conversion_plan(spec)
    if args.json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    print("# YOLO model conversion plan")
    print("")
    print("## 1. Export ONNX")
    print(plan["steps"][0]["command"])
    print("")
    print("## 2. Convert ONNX to QNN context binary")
    for cmd in plan["steps"][1]["commands"]:
        print(cmd)


if __name__ == "__main__":
    main()

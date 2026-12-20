"""Make the YuNet model accept any input size, for the browser.

The ONNX file in models/ declares a fixed 640x640 input, but the network is
fully convolutional (its reshapes use -1 and its upsampling uses scales), which
is why OpenCV can run it at any size. onnxruntime checks the declared shape, so
this copy declares height and width as free dimensions. The weights are
untouched.

    python web/scripts/yunet_any_size.py
"""

from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "models/face_detection_yunet_2023mar.onnx"
TARGET = ROOT / "web/public/models/yunet.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_param = "anchors"
    del model.graph.value_info[:]   # stale 640x640 shapes for the inner tensors
    onnx.checker.check_model(model)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, TARGET)
    print(f"Saved {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

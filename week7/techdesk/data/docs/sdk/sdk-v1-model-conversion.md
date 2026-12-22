---
title: SDK 1.4 Model Conversion with kconv (legacy)
product: kestrel-sdk
versions: ["1.4"]
doc_type: guide
---

# SDK 1.4 Model Conversion with kconv (legacy)

SDK 1.4 uses the `kconv` command-line tool to convert ONNX models to the `.kbin` format.

## Supported inputs

- ONNX opset 11 to 13
- INT8 quantization only (no FP16, no INT16)

## Converting a model

```bash
kconv --input model.onnx --output model.kbin --calib ./calib_images/
```

`kconv` needs a calibration folder with at least 50 representative samples.

## Compatibility

`.kbin` files only load in SDK 1.4. SDK 2.x cannot load them and fails with E14 (incompatible model format). To move to SDK 2.x, convert the original ONNX model again with `kestrel-convert`.

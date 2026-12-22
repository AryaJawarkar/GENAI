---
title: SDK 2.x Model Conversion with kestrel-convert
product: kestrel-sdk
versions: ["2.0", "2.1"]
doc_type: guide
---

# SDK 2.x Model Conversion with kestrel-convert

`kestrel-convert` turns an ONNX model into a `.kmodel` file that runs on the NX2 NPU.

## Supported inputs

| | SDK 2.0 | SDK 2.1 |
|---|---|---|
| ONNX opset | 13 – 17 | 13 – 18 |
| Data types | INT8, FP16 | INT8, INT16, FP16 |
| Per-channel quantization | No | Yes (`--per-channel`) |

## Basic conversion

```bash
kestrel-convert model.onnx -o model.kmodel --dtype int8 --calib ./calib_images/
```

## Calibration data

INT8 and INT16 quantization need a calibration set of representative inputs. Use at least 100 samples; 300 samples are recommended for detection models. Calibration with fewer than 100 samples is refused with an error.

## INT16 and per-channel quantization (SDK 2.1)

SDK 2.1 adds `--dtype int16` for models that lose too much accuracy in INT8, and `--per-channel` for per-channel weight quantization. INT16 runs at half the INT8 throughput (4 TOPS in performance mode).

## Unsupported operators

If the model contains an operator the NPU does not support, conversion fails with E21 (unsupported operator). Add `--cpu-fallback` to run unsupported operators on the CPU instead. This works but is slower, because data moves between the NPU and the CPU.

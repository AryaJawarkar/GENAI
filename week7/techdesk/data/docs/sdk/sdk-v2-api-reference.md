---
title: SDK 2.x Runtime API Reference
product: kestrel-sdk
versions: ["2.0", "2.1"]
doc_type: guide
---

# SDK 2.x Runtime API Reference

## Runtime

`Runtime(device="npu", power_mode="balanced", npu_memory_pool="1.0G", timeout_ms=5000)`

| Parameter | Default | Notes |
|---|---|---|
| device | "npu" | "npu" or "cpu" |
| power_mode | "balanced" | "performance", "balanced" or "low-power" |
| npu_memory_pool | "1.0G" | Size of the NPU memory pool, maximum "1.5G" |
| timeout_ms | 5000 | Inference timeout in milliseconds |

## Batch size limits

| | SDK 2.0 | SDK 2.1 |
|---|---|---|
| Maximum batch size | 8 | 16 |

Passing a larger batch raises `ValueError`.

## Model methods

- `rt.load_model(path)` loads a `.kmodel` file and returns a `Model`.
- `model.infer(inputs)` runs one synchronous inference.
- `model.infer_async(inputs)` returns a future. Available from SDK 2.1 only.
- `model.info()` returns input shapes, data type and memory use.

## Errors

The runtime raises `KestrelError` with an error code. The most common are E12 (model file not found), E14 (incompatible model format), E42 (NPU firmware mismatch) and E57 (NPU out of memory). See the Error Code Reference runbook.

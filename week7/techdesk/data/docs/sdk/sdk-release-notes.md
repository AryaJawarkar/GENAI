---
title: Kestrel SDK Release Notes
product: kestrel-sdk
versions: ["1.4", "2.0", "2.1"]
doc_type: release_notes
---

# Kestrel SDK Release Notes

## SDK 2.1.0 (2026-09-15)

### New features
- INT16 quantization (`kestrel-convert --dtype int16`).
- Per-channel quantization (`--per-channel`).
- Asynchronous inference with `model.infer_async()`.
- Maximum batch size raised from 8 to 16.
- ONNX opset 18 support.

### Breaking changes
- Requires NPU firmware 3.2.0 or newer. Older firmware fails with E42 (NPU firmware mismatch). Update with `kestrel-fw update --npu` before upgrading the SDK.

### Known issues
- E57 (NPU out of memory) can occur with batch sizes above 12 when the model is larger than 200 MB. Workaround: keep the batch size at 12 or below, or raise the pool with `Runtime(npu_memory_pool="1.5G")`.

## SDK 2.0.0 (2026-01-20)

### Breaking changes
- New `Runtime` API. `kestrel.npu.enable()` and `kestrel.load()` were removed.
- New `.kmodel` format and the `kestrel-convert` tool replace `.kbin` and `kconv`. Old models fail with E14.
- Python 3.8 and 3.9 are no longer supported (Python 3.10 – 3.12).
- Requires NPU firmware 3.0.0 or newer.

### New features
- FP16 inference.
- Maximum batch size raised from 4 to 8.
- `power_mode` argument on `Runtime`.

## SDK 1.4.3 (2025-09-02)

- Security fix in the model loader.
- Last planned feature-free maintenance release. SDK 1.4 reaches end of support on 2027-06-30.

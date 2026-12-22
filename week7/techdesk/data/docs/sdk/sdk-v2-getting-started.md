---
title: Kestrel SDK 2.x Getting Started
product: kestrel-sdk
versions: ["2.0", "2.1"]
doc_type: guide
---

# Kestrel SDK 2.x Getting Started

SDK 2.x is the current release line. It replaces the module-level API of SDK 1.4 with a `Runtime` object.

## Requirements

| | SDK 2.0 | SDK 2.1 |
|---|---|---|
| Python | 3.10 – 3.12 | 3.10 – 3.12 |
| NPU firmware | 3.0.0 or newer | 3.2.0 or newer |
| Kestrel OS | 5.x | 5.x |

Python 3.8 and 3.9 are not supported in SDK 2.x.

## Installation

```bash
pip install "kestrel-sdk>=2.0,<3"
```

Check the installed version with `python -c "import kestrel; print(kestrel.__version__)"`.

## Enabling the NPU

In SDK 2.x you enable the NPU by creating a runtime on the NPU device:

```python
from kestrel import Runtime

rt = Runtime(device="npu", power_mode="balanced")
```

`power_mode` accepts `"performance"`, `"balanced"` (default) or `"low-power"`. The SDK 1.4 call `kestrel.npu.enable()` was removed in 2.0 and raises `AttributeError`.

## Running a model

```python
model = rt.load_model("detector.kmodel")
outputs = model.infer(inputs)
```

SDK 2.x loads `.kmodel` files produced by `kestrel-convert`. Models in the old `.kbin` format fail with E14 and must be converted again.

---
title: Kestrel SDK 1.4 Getting Started (legacy)
product: kestrel-sdk
versions: ["1.4"]
doc_type: guide
---

# Kestrel SDK 1.4 Getting Started (legacy)

SDK 1.4 is the legacy release line. It receives security fixes only and reaches end of support on 2027-06-30. New projects should use SDK 2.x.

## Requirements

- Python 3.8, 3.9 or 3.10
- NPU firmware 2.5.0 or newer
- Kestrel OS 4.x

## Installation

```bash
pip install "kestrel-sdk==1.4.*"
```

## Enabling the NPU

In SDK 1.4 the NPU is off until you enable it explicitly:

```python
import kestrel

kestrel.init()
kestrel.npu.enable(mode="fast")   # "fast" = performance mode, "efficient" = low-power mode
```

The default mode can also be set system-wide in `/etc/kestrel/npu.conf` with the line `mode=fast`.

## Running a model

SDK 1.4 loads models in the `.kbin` format produced by the `kconv` converter:

```python
model = kestrel.load("detector.kbin")
outputs = model.run(inputs)
```

The maximum batch size in SDK 1.4 is 4.

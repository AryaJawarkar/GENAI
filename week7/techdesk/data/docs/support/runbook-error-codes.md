---
title: Error Code Reference
product: kestrel-k1
versions: [all]
doc_type: runbook
---

# Error Code Reference

Every Kestrel error has a code of the form `E` + two digits. The code appears in SDK exceptions (`KestrelError`), in `kestrel-diag` output and in the system log (`journalctl -u kestreld`).

## Error code table

| Code | Name | Typical cause | First fix to try |
|---|---|---|---|
| E12 | Model file not found | Wrong path or missing file | Check the path passed to `load_model` |
| E14 | Incompatible model format | `.kbin` model loaded in SDK 2.x, or `.kmodel` in SDK 1.4 | Convert the ONNX model again with the converter for your SDK version |
| E21 | Unsupported operator | The model uses an operator the NPU cannot run | Convert with `--cpu-fallback` (SDK 2.x) |
| E31 | Thermal throttling | Junction temperature reached 85 °C | Add a heatsink or fan, or use balanced mode |
| E33 | Thermal shutdown | Junction temperature reached 95 °C | Improve cooling before restarting |
| E42 | NPU firmware mismatch | NPU firmware is older than the SDK requires | Update firmware, see the E42 runbook |
| E57 | NPU out of memory | Model plus batch exceed the NPU memory pool | Reduce batch size or raise `npu_memory_pool` (max 1.5G) |
| E63 | Camera timeout | No frame received from the camera within 2000 ms | See the camera troubleshooting runbook |
| E77 | Power brownout | Input voltage fell below 4.75 V | Use a 5 V / 3 A supply and a short cable |

## Collecting diagnostics

Run `kestrel-diag --bundle`. It writes `/tmp/kestrel-diag-<date>.tar.gz` with logs, firmware versions and thermal history. Attach this file to every support ticket.

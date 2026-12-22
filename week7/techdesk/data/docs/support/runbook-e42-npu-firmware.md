---
title: Runbook E42 NPU Firmware Mismatch
product: kestrel-sdk
versions: ["2.0", "2.1"]
doc_type: runbook
---

# Runbook: E42 NPU Firmware Mismatch

E42 means the NPU firmware on the board is older than the installed SDK requires. It usually appears right after upgrading the SDK.

## Required firmware versions

| SDK version | Minimum NPU firmware |
|---|---|
| 2.0 | 3.0.0 |
| 2.1 | 3.2.0 |

## Steps

1. Check the current firmware version: `kestrel-info --npu`.
2. Compare it with the table above.
3. Update the firmware: `sudo kestrel-fw update --npu`. The update takes about 90 seconds. The status LED alternates red and green during the update. Do not unplug the board.
4. Reboot: `sudo reboot`.
5. Run `kestrel-info --npu` again and confirm the new version.
6. Run your application again.

## If E42 persists after the update

If the firmware version is correct but E42 still appears:

1. Run `kestrel-fw verify --npu`. A checksum failure means the firmware image is corrupted; run the update again with `--force`.
2. If the verify step passes and E42 continues, collect diagnostics with `kestrel-diag --bundle` and open a support ticket with severity P2. Include the SDK version, the output of `kestrel-info --npu`, the steps you already tried, and the diagnostics bundle.

---
title: Kestrel K1 Datasheet
product: kestrel-k1
versions: [all]
doc_type: datasheet
---

# Kestrel K1 Datasheet

The Kestrel K1 is a credit-card-sized edge-AI development board made by Kestrel Devices. It combines a quad-core CPU with a dedicated neural processing unit (NPU) for running quantized neural networks on-device. This datasheet lists the electrical, mechanical and thermal specifications of board revision B (rev-B).

## Overview

| Item | Value |
|---|---|
| SoC | Kestrel KS-410 |
| CPU | 4 × Arm Cortex-A55, up to 1.8 GHz |
| NPU | Kestrel NX2, up to 8 TOPS (INT8) |
| Memory | 4 GB LPDDR4X, shared between CPU and NPU |
| Storage | 32 GB eMMC on board, microSD slot (up to 512 GB) |
| Dimensions | 85 × 56 × 18 mm |
| Weight | 48 g |
| Warranty | 24 months |

## Power

### Input voltage

The K1 is powered with 5 V DC through the USB-C port (USB Power Delivery) or through the 2-pin power header. The accepted input range is 4.75 V to 5.5 V. The absolute maximum input voltage is 6.0 V; applying more than 6.0 V can permanently damage the board and is not covered by the warranty. Below 4.75 V the board reports error E77 (power brownout).

### Supply requirements

Use a supply rated for at least 5 V / 3 A (15 W). Peak current during NPU start-up and USB device enumeration can reach 2.4 A for up to 50 ms.

### Typical power consumption

Measured at 5.0 V input, 25 °C ambient, no USB devices attached.

| Power mode | NPU throughput | CPU max clock | Typical current | Typical power |
|---|---|---|---|---|
| Performance | 8 TOPS | 1.8 GHz | 900 mA | 4.5 W |
| Balanced (default) | 6 TOPS | 1.4 GHz | 600 mA | 3.0 W |
| Low-power | 4 TOPS | 1.0 GHz | 450 mA | 2.25 W |
| Idle (NPU off) | 0 TOPS | 0.6 GHz | 240 mA | 1.2 W |

## NPU

The Kestrel NX2 NPU supports INT8, INT16 and FP16 inference. Peak throughput is 8 TOPS for INT8, 4 TOPS for INT16 and 2 TOPS for FP16, all in performance mode. The NPU uses a memory pool carved out of the shared LPDDR4X. The default pool size is 1.0 GB and the maximum is 1.5 GB. Requests that exceed the pool fail with error E57.

## Connectivity and I/O

- Wi-Fi 6 (802.11ax) and Bluetooth 5.2
- 1 × Gigabit Ethernet
- 2 × USB 3.0 Type-A, 1 × USB-C (power and data)
- 2 × 4-lane MIPI CSI-2 camera connectors
- 1 × MIPI DSI display connector
- 40-pin expansion header (see the K1 Pinout Reference)

GPIO pins use 3.3 V logic and are not 5 V tolerant. Each GPIO pin can source or sink at most 16 mA, and the total current across all GPIO pins must not exceed 50 mA.

## Thermal

| Parameter | Value |
|---|---|
| Operating ambient temperature | 0 °C to 50 °C |
| Storage temperature | -20 °C to 70 °C |
| Throttling starts (junction) | 85 °C, error E31 is logged |
| Thermal shutdown (junction) | 95 °C, error E33 is logged |

Without a heatsink, sustained performance-mode workloads reach the throttling point after roughly 6 minutes at 25 °C ambient. See the K1 Thermal Design Guide.

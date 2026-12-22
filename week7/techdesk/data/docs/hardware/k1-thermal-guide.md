---
title: K1 Thermal Design Guide
product: kestrel-k1
versions: [all]
doc_type: guide
---

# K1 Thermal Design Guide

The KS-410 SoC throttles when its junction temperature reaches 85 °C and shuts down at 95 °C. This guide explains how to keep the K1 below those limits.

## Throttling behaviour

When the junction temperature reaches 85 °C the firmware logs E31 and lowers the CPU and NPU clocks in steps of 10% every 2 seconds until the temperature stops rising. Inference keeps running but slower. Clocks return to normal when the temperature falls below 80 °C. If the temperature reaches 95 °C the board logs E33 and powers off to protect the SoC.

Check the current temperature with `kestrel-info --thermal`.

## Cooling options

| Cooling | Sustained performance mode at 25 °C ambient |
|---|---|
| None (bare board) | Throttles after about 6 minutes |
| Passive heatsink (K1-HS1) | Throttles after about 25 minutes |
| Heatsink with 30 mm fan (K1-FAN1) | No throttling up to 40 °C ambient |

The fan connects to the 2-pin fan header (5 V, max 200 mA) next to the USB-C port. The fan turns on at 60 °C and runs at full speed above 75 °C.

## Enclosures

Leave at least 10 mm of free air above the heatsink. In a closed enclosure without ventilation, use balanced or low-power mode. The operating ambient range of the board is 0 °C to 50 °C.

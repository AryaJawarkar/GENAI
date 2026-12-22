---
title: K1 Power Design Guide
product: kestrel-k1
versions: [all]
doc_type: guide
---

# K1 Power Design Guide

This guide explains how to power the Kestrel K1 reliably, how to choose a power mode, and how to estimate battery life.

## Choosing a power supply

Use a 5 V supply rated for at least 3 A (15 W). USB-C chargers must support USB Power Delivery at 5 V / 3 A. Cheap cables with thin wires cause voltage drop under load; if the voltage at the board falls below 4.75 V the board raises E77 (power brownout) and may reboot. Keep USB-C cables shorter than 1 m.

## Power modes

The K1 has three run modes and an idle state. Balanced is the default after boot.

| Mode | Use it when | Typical power at 5 V |
|---|---|---|
| Performance | Maximum NPU throughput (8 TOPS) is needed and the board has cooling | 4.5 W |
| Balanced | General use, no active cooling (6 TOPS) | 3.0 W |
| Low-power | Battery operation, slower inference is acceptable (4 TOPS) | 2.25 W |

### Switching modes

- From the command line: `kestrel-config set power.mode low-power` (takes effect immediately, no reboot).
- From SDK 2.x code: `Runtime(device="npu", power_mode="low-power")`.
- SDK 1.4 uses `kestrel.npu.enable(mode="efficient")` for low-power and `mode="fast"` for performance.

## Battery operation

To estimate battery life, divide the battery energy by the board's power draw, then multiply by the efficiency of your DC-DC converter.

battery life (hours) = battery energy (Wh) × converter efficiency ÷ board power (W)

Example: a 10 Wh battery pack, a converter with 85% efficiency and the board in low-power mode (2.25 W): 10 × 0.85 ÷ 2.25 ≈ 3.8 hours. Ignoring converter losses the same pack would last about 4.4 hours, which is an over-estimate.

Battery voltage sag under load is the most common cause of E77 on battery-powered builds. Use a regulated 5 V output rather than connecting cells directly.

## Power over Ethernet

The optional K1 PoE HAT powers the board from an IEEE 802.3af PoE switch. It delivers up to 12 W to the board, which is enough for every power mode except sustained performance mode with USB peripherals attached.

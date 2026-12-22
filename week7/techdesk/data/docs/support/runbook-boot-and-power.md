---
title: Runbook Boot and Power Problems
product: kestrel-k1
versions: [all]
doc_type: runbook
---

# Runbook: Boot and Power Problems

## Status LED codes

| LED pattern | Meaning |
|---|---|
| Green heartbeat (blinks once per second) | Running normally |
| Solid red | Power is present but the board did not boot |
| Red blinks 3 times, then pauses (repeating) | Undervoltage, E77 |
| Red and green alternating | Firmware update in progress, do not unplug |
| No light | No power reaching the board |

## Board does not boot (solid red)

1. Remove the microSD card and try booting from eMMC.
2. If it boots from eMMC, re-flash the microSD card with the Kestrel OS image.
3. If it does not boot from eMMC either, hold the RECOVERY button while powering on and re-flash eMMC with `kestrel-flash --emmc`.

## Undervoltage and E77

E77 means the input voltage dropped below 4.75 V.

1. Use a supply rated for at least 5 V / 3 A.
2. Use a USB-C cable shorter than 1 m.
3. Disconnect power-hungry USB devices, or power them from a powered hub.
4. On batteries, use a regulated 5 V output.
5. Measure the voltage on pins 2 and 6 of the header under load; it should stay between 4.75 V and 5.5 V.

## Random reboots under load

Random reboots during heavy NPU work are almost always E77 or E33. Check `journalctl -u kestreld | grep -E "E77|E33"` to see which one.

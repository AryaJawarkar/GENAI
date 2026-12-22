---
title: Runbook Camera Troubleshooting
product: kestrel-k1
versions: [all]
doc_type: runbook
---

# Runbook: Camera Troubleshooting

## Supported camera sensors

The K1 supports cameras with these sensors on its two MIPI CSI-2 connectors: Sony IMX219, Sony IMX477 and OmniVision OV5647. Other sensors need a custom device-tree overlay.

## E63 camera timeout

E63 means no frame arrived from the camera within 2000 ms.

1. Power off the board before touching the ribbon cable.
2. Check the ribbon orientation: the blue stiffener faces the Ethernet port on CAM0 and CAM1.
3. Re-seat the cable and make sure the connector latch is fully closed.
4. Run `kestrel-cam --probe`. It lists the detected sensors and the connector they are on.
5. If no sensor is listed, try the other connector (CAM1) to rule out a damaged port.

## Low frame rate

At 1080p the K1 captures up to 60 frames per second per camera. With two cameras at 1080p the combined limit is 90 frames per second. If the frame rate is lower, check for E31 throttling with `kestrel-info --thermal`.

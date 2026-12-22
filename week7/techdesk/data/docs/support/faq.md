---
title: Kestrel K1 FAQ
product: kestrel-k1
versions: [all]
doc_type: faq
---

# Kestrel K1 FAQ

## Can I connect 5 V sensors to the GPIO pins?

No. GPIO pins use 3.3 V logic and are not 5 V tolerant. Use a level shifter.

## Can I run my SDK 1.4 models on SDK 2.x?

Not directly. SDK 2.x cannot load `.kbin` files (E14). Convert the original ONNX model again with `kestrel-convert`.

## Which Python version should I use?

Use Python 3.10, 3.11 or 3.12 with SDK 2.x. SDK 1.4 supports Python 3.8 to 3.10.

## How do I check which SDK and firmware versions I have?

Run `kestrel-info --npu` for the NPU firmware, and `python -c "import kestrel; print(kestrel.__version__)"` for the SDK.

## Does the K1 need a fan?

Not for balanced or low-power mode at normal room temperature. For sustained performance mode, use the K1-FAN1 heatsink and fan, or the board throttles after a few minutes.

## Can the K1 run large language models?

The NX2 NPU is designed for vision and audio models. Small transformer models up to about 300 MB (INT8) fit within the 1.5 GB NPU memory pool, but large language models do not.

## Where do I report a bug?

Open a support ticket and follow the Support Policy for severity and required information.

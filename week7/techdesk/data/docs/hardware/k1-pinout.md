---
title: Kestrel K1 Pinout Reference
product: kestrel-k1
versions: [all]
doc_type: datasheet
---

# Kestrel K1 Pinout Reference

The K1 has a 40-pin expansion header. Odd-numbered pins are on the inner row, even-numbered pins on the outer row. All GPIO signals use 3.3 V logic. None of the pins are 5 V tolerant: connecting a 5 V signal to a GPIO pin can damage the SoC.

## Power and ground pins

| Pin | Function |
|---|---|
| 1, 17 | 3.3 V output (max 500 mA total) |
| 2, 4 | 5 V output (from the board input, max 1 A total) |
| 6, 9, 14, 20, 25, 30, 34, 39 | Ground |

## Signal pins

| Pin | Default function | GPIO name | Alternate function |
|---|---|---|---|
| 3 | I2C1_SDA | GPIO_2 | — |
| 5 | I2C1_SCL | GPIO_3 | — |
| 8 | UART0_TX | GPIO_14 | — |
| 10 | UART0_RX | GPIO_15 | — |
| 11 | General purpose | GPIO_17 | — |
| 12 | PWM0 | GPIO_18 | I2S_CLK |
| 19 | SPI0_MOSI | GPIO_10 | — |
| 21 | SPI0_MISO | GPIO_9 | — |
| 23 | SPI0_SCLK | GPIO_11 | — |
| 24 | SPI0_CS0 | GPIO_8 | — |
| 32 | PWM1 | GPIO_12 | — |
| 36 | NPU_BUSY indicator | GPIO_16 | General purpose |

All other pins are reserved and must be left unconnected.

## GPIO electrical limits

Each GPIO pin can source or sink at most 16 mA. The total current drawn from all GPIO pins together must not exceed 50 mA. Use a transistor or a driver board for LED strips, relays and motors.

## NPU_BUSY pin

By default, GPIO_16 (pin 36) goes high while the NPU is running an inference. This is useful for measuring inference latency with a logic analyser. To use GPIO_16 as a normal GPIO, disable the indicator with `kestrel-config set npu.busy_pin off` and reboot.

## UART console

The serial console is on UART0 (pins 8 and 10) at 115200 baud, 8N1. Connect a 3.3 V USB-to-serial adapter; a 5 V adapter can damage the board.

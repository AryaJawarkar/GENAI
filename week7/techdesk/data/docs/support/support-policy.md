---
title: Support Policy and Ticket Severities
product: kestrel-k1
versions: [all]
doc_type: guide
---

# Support Policy and Ticket Severities

## Severity levels

| Severity | Definition | First response time |
|---|---|---|
| P1 | Production system down, no workaround | 4 hours |
| P2 | Major function broken, no workaround | 1 business day |
| P3 | Function impaired, a workaround exists | 3 business days |
| P4 | Question, documentation request or feature request | 5 business days |

Choose the lowest severity that honestly describes the impact. Tickets with an unclear severity are triaged as P3.

## What to include in a ticket

- Board serial number (`kestrel-info --serial`)
- SDK version and NPU firmware version (`kestrel-info --npu`)
- The error code, if there is one
- What you were doing when the problem happened
- The troubleshooting steps you already tried, and their results
- The diagnostics bundle from `kestrel-diag --bundle`

## Warranty

The K1 has a 24-month warranty from the date of purchase. Damage caused by applying more than 6.0 V to the power input, or 5 V signals to GPIO pins, is not covered.

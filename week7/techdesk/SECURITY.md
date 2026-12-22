# Security notes

The threat model and guardrail design are in [quality-and-safety.md](quality-and-safety.md) Part E.
This file records **accepted dependency risks**: vulnerabilities that `pip-audit` reports, that
we have reviewed, and that CI is told to ignore. Each one has a reason and a review date. When
a fixed version is released, upgrade and remove the entry (and its `--ignore-vuln` in
[.github/workflows/techdesk-ci.yml](../../.github/workflows/techdesk-ci.yml) at the GENAI repo root).

| ID | Package | Pulled in by | Why it doesn't affect TechDesk | Fix available? | Reviewed |
|---|---|---|---|---|---|
| CVE-2026-137940 | pillow 13.0.0 | fastembed (only for image embeddings) | Crash via `ImageMath` divide/modulo on a crafted mode-`I` TIFF. TechDesk embeds text only and never opens or processes images. | No (none listed at review) | 2026-12-22 |

## Reporting

This is a portfolio project. Report issues by opening a GitHub issue. Never put real keys in an issue.

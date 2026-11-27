# Delivery checks — 2026-11-27

- VERIFIED: seven tests in `test_roster_delivery`, `test_mip_diagnostics`, `test_mip_media` passed; final invocation ran7 tests in0.145s. Source/core real-data tests are separately retained in core_smoke_results.json.
- VERIFIED: Git staged diff whitespace check passed; no checkpoint, archive or partial transfer staged.
- VERIFIED: 2488 original statistical decision rows are retained in calls.csv, 350 statistical episode rows in episodes.csv, including200 independent policy episodes on50 paired scenes. Media runs are not counted as extra evidence.
- VERIFIED: all50 independent initial observations match across the four methods; the exact preregistration/source/media checks are in verification.json. This is not a claim of identical internal simulation randomness throughout divergent policies.
- VERIFIED: final host check reached all four RTX3090 cards; each reported1MiB,0% utilization and no compute processes. No overnight training was left running.
- VERIFIED: training best files have SHA-checked copies on the other laboratory storage volume. Representative videos are public; complete raw trajectory/video/optimizer assets are retained outside Git.
- FAILED: new models have not demonstrated a reliable quality–efficiency improvement over Fast DP. Do not reclassify that outcome as success merely because code/tests/training ran.

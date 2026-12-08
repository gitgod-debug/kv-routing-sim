# Three questions about the headline cell

Shared prompts: 1. Load: 2 sessions a second. Calibration A. Target: p95 time to first token at most 2,000 ms. Registered in `configs/headline_checks.yaml` before any run. Made by `scripts/run_headline_checks.py`, generated `2026-12-08T16:26:27+00:00` at `73832f7`. These are simulated T4 figures on generated traffic.

## D1. The same traffic, ten times as long: held

The grid's trace has 800 requests. The long one has 8,000, and the first 800 completions can be left out as a warm-up.

| Policy | 800 requests (the grid) | 8,000 requests | 8,000, warm-up left out |
|---|---:|---:|---:|
| session-sticky | 5 | 6 | 6 |
| round-robin | 7 | 8 | 8 |
| least-loaded | 10 | 12 | 12 |
| balanced prefix-affinity | 10 | 9 | 9 |

(a) Session-sticky needs the fewest: held. (b) Session-sticky on 4 to 6 GPUs and round-robin on 6 to 8: held. (c) Least-loaded and balanced prefix-affinity each need more than round-robin: held.

## D2. Other targets: failed

GPUs needed at each target, on the grid's trace and on the long one with the warm-up left out.

| Policy | 1,000 ms | 2,000 ms | 4,000 ms | 1,000 ms, long | 2,000 ms, long | 4,000 ms, long |
|---|---:|---:|---:|---:|---:|---:|
| session-sticky | 7 | 5 | 4 | 7 | 6 | 6 |
| round-robin | 9 | 7 | 6 | 9 | 8 | 8 |
| least-loaded | not on 16 | 10 | 6 | not on 16 | 12 | 8 |
| balanced prefix-affinity | not on 16 | 10 | 5 | not on 16 | 9 | 8 |

(a) At 1,000 ms and at 4,000 ms no policy needs fewer GPUs than session-sticky: held. (b) From 2,000 ms to 4,000 ms no count falls by more than 2: failed.

## D3. Least-loaded against round-robin: failed

Means over 20 router seeds, on the grid's trace. A follow-up is a session's second, third or fourth request. The replay is open-loop: a follow-up arrives 6 s after the turn before it, whether or not that turn has finished.

| GPUs | Follow-ups on the replica of the turn before: round-robin | least-loaded | Prompt tokens computed per request: round-robin | least-loaded | Seeds within the target: round-robin | least-loaded |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 17.3% | 19.7% | 283 | 283 | 0 of 20 | 0 of 20 |
| 6 | 18.3% | 16.2% | 297 | 294 | 0 of 20 | 0 of 20 |
| 7 | 17.5% | 14.1% | 297 | 303 | 20 of 20 | 0 of 20 |
| 8 | 11.3% | 12.1% | 316 | 310 | 20 of 20 | 12 of 20 |
| 9 | 10.2% | 10.7% | 320 | 318 | 20 of 20 | 13 of 20 |
| 10 | 8.7% | 11.5% | 322 | 319 | 20 of 20 | 20 of 20 |
| 11 | 7.8% | 10.8% | 329 | 323 | 20 of 20 | 20 of 20 |
| 12 | 6.2% | 9.7% | 338 | 329 | 20 of 20 | 20 of 20 |

At 7, 8, 9 and 10 GPUs: (a) least-loaded sends fewer follow-ups to the replica of the turn before: failed. (b) Least-loaded computes more prompt tokens per request: failed. (c) At 7 GPUs round-robin holds the target on more seeds: held.

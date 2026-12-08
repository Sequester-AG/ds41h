# Cold-prefix singleflight CPU replay

Run from the repository root:

```sh
sh fpr/core/tests/prefix_singleflight/run_cpu.sh
```

Requires a C++17 compiler and Python 3; no model, CUDA or GPU is needed. The
replay uses the native rank scheduler and KV manager with simulated worker
completion. Reported rows and scheduling steps are not GPU throughput or wall
clock latency measurements.

The runner compares `HERZ_PREFIX_SINGLEFLIGHT=0` and `=1`. It covers 4/8/30
followers sharing a new suffix after a warm prefix, unrelated prefixes, an
already cached prefix, producer cancellation, deadline expiry, and unrelated
requests behind deferred followers (including a 62-request wave). Each replay
checks completion, per-request output counts and KV invariants. The different
prefix and already cached controls must match with the flag enabled or disabled.

## Runtime behavior

`HERZ_PREFIX_SINGLEFLIGHT=1` enables the admission hint; it is off by default.
Only eligible text requests with at least 4,096 uncached shared tokens and
64-token KV pages may follow an active producer of the same priority. Matching
uses chained block hashes. The follower still goes through the normal KV lookup
and admission path. The hint does not transfer KV pages or reuse uncommitted KV.

Deferral ends when the producer publishes the target, disappears, is preempted,
or the 0.5-second deadline expires at an admission pass. The scan limits deferral
to 32 followers per pass, allowing other waiting work to proceed. A deadline is
not a wall-clock service guarantee; it is checked when admission next runs.

On the R12 baseline used for this proposal, the original-vs-disabled replay was
identical in all nine cases. In the 8-follower warm-prefix case, scheduled
prefill rows after the arrival wave were 68,608 disabled and 11,264 enabled.
The unrelated-prefix control was 1,116,160 in both modes. These are synthetic
scheduler-work counts, separate from the live GPU observations in the PR.

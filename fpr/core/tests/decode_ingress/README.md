# Decode ingress fairness CPU regression

Run from the repository root:

```sh
sh fpr/core/tests/decode_ingress/run_cpu.sh
```

Requires a C++17 compiler and Python 3; no model, CUDA or GPU is needed. The
runner copies the native core, lifecycle, scheduler and KV sources to a temporary
directory. It stubs only the unused xgrammar backend and uses a simulated GPU
worker. The repository sources are not modified.

The suite exercises synchronous and asynchronous `step_once`, plus the real
asynchronous busy-loop thread. It checks the admission count before the next
schedule, continued service to the active stream, FIFO order, no missing or
duplicate admissions, a utility reply, abort handling, idle operation, short
prompts, the exact budget boundary, arrivals while draining, and an empty queue.

## Runtime behavior

`HERZ_INGRESS_FAIR=1` enables the feature; it is off by default. After a schedule
that contained decode, the core admits up to a 131,072-presented-token budget
before giving the scheduler another turn. It always admits the first whole
request, even if it exceeds the budget. A queued control message and its FIFO
predecessors can exceed the budget so that controls are not delayed by a yield.
The budget applies to presented prompt tokens, not uncached tokens or GPU work.

This changes admission timing, not GPU prefill chunking. Long admissions can
take longer to reach the scheduler, and a single large admission or a control
burst can still cause a pause. The regression's eight 180k-token admissions
ahead of an active stream fall from eight before the next scheduling turn to
one when enabled, including in the real core-loop thread. CPU timing printed
by the harness is diagnostic only; it is not a GPU throughput benchmark.

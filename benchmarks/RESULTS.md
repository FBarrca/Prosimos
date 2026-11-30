# Native evaluation benchmark

Measured on the same Linux x86-64 workspace with Python 3.12.14, seed 43,
`LoanApp_sequential_9-5.bpmn` and `LoanApp_arrival_fix_10.json`. Each table value
is the median of five warm repetitions; repeat 0 is excluded. Baseline and new
runs were sequential, with no test suite running concurrently. These are local
measurements, not CI performance gates or guarantees for other models.

Baseline: Prosimos `6646a664`, Cimba Python `5643e3e7`, C core `31febe53`.
Optimized Cimba Python: `c66a33a6` (C core `6a41e579`). Prosimos code is in this PR.
The baseline used a separately built, unmodified wheel; the editable import
finder was disabled for that process.

| Cases | Baseline CSV | Updated CSV | Prepared events | Prepared timestamps | Prepared summary |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 32.327 ms | 30.966 ms | 9.990 ms | 8.900 ms | 13.766 ms |
| 10,000 | 146.374 ms | 117.012 ms | 56.404 ms | 50.091 ms | 76.152 ms |

At 10,000 cases the existing CSV API is about 20% faster. The prepared timestamps
path is about 2.92x faster than the previous CSV path, combining reuse and reduced
capture with removal of CSV work. That comparison is a workflow improvement, not
a claim that the simulation kernel alone became 2.92x faster. Preparation and cold
compilation are excluded from the prepared warm timings, and are recorded
separately in the raw JSON. Summary mode still captures events internally.

The primitive benchmark records nine values per event for one million events:
median native time was 203.1 ms for scalar appends and 86.3 ms for bulk appends
(2.35x). Corresponding native CPU times were 192.5 ms and 84.4 ms. Both modes
capture the same values and include native teardown. See `primitives.json` for
individual trials and short/long-duration calendar measurements.

Reproduce using `benchmark_native.py` and Cimba Python's
`benchmark/capture_calendar.py`; see `NATIVE_API.md`. Raw measurements are
`baseline.json`, `optimized.json`, and `primitives.json`.

## Verification

- C core: 28 Meson tests passed in a debugoptimized build.
- Cimba Python: 451 passed, 2 skipped, 1 deselected. Nineteen focused tests also
  passed after final finite-time and timing-metadata adjustments.
- Prosimos: 251 passed, 8 skipped. Includes exact compact/detailed CSV parity,
  in-memory timestamp parity, old-result lifetime, distribution reconfiguration,
  calendar resize, and zero-case behavior.
- The deselected Cimba test spawns 40,000 processes and aborts on guarded-stack
  allocation (`mprotect`) in this environment. The same abort was reproduced
  using the unmodified baseline wheel; the test has not been weakened or removed.
- A shared legacy Prosimos fixture now restores JSON inputs after tests. Without
  this, a prior priority/batching test polluted the timer parity fixture and
  caused unrelated random batch UUIDs to be compared.

# Repeated native evaluations

`PreparedSimulation` parses BPMN and scenario JSON once, then reuses Cimba's
compiled classes, layout and descriptor tables across evaluations. Existing
`run_simulation` calls and their return values are unchanged.

```python
from prosimos.native.api import PreparedSimulation

simulation = PreparedSimulation(
    "model.bpmn", "scenario.json", 10_000,
    starting_at="2024-01-01T00:00:00+00:00",
)
result = simulation.run(seed=43, mode="timestamps")
# int64 microseconds relative to result.epoch, in dispatch order:
enabled, started, ended = result.times.T
```

Modes:

- `timestamps`: only the three time columns are captured for events included in
  the log. No CSV, datetime objects per event, or TaskEvent objects are built.
- `events`: read-only numeric event rows plus microsecond timestamps. Rows have
  case, node, resource, enabled, start, end, duration, batch, worked columns;
  time values in rows are seconds. Node/resource IDs index `result.nodes` and
  `result.resources`; resource -1 is a timer. This mode includes timer rows.
- `summary`: compact crisp-calendar KPI calculation, exposed as
  `result.summary` (LogInfo with task and process summaries). The current
  implementation computes summaries from event captures; it is not a constant
  memory streaming reducer. Fuzzy summaries require detailed mode.
- `detailed`: the legacy SimBPMEnv, with TaskEvent/Trace objects and attributes.

The numeric modes return warning records without changing the global warning
logger. `warnings` contains case/node index pairs; `routing_warnings` contains
node/kind pairs, using the existing native warning codes. Event attributes and
batch UUID formatting remain available through the detailed/file APIs.

Use `total_cases=` and `starting_at=` on `run` to change those values for one
trial. Seeds are explicit and use Cimba's existing seed derivation. A prepared
instance is intended for sequential calls; separate instances can be used by
separate callers. Old result views remain valid after subsequent runs.

```python
simulation.configure(
    task_durations={(task_id, resource_id): parsed_duration_distribution},
    resource_calendars={resource_id: parsed_resource_calendar},
    arrival_distribution=parsed_arrival_distribution,
)
result = simulation.run(seed=43, mode="events", total_cases=5000)
```

Configuration accepts the same parsed distributions and calendars as the
scenario builder. Scalar and same-length array changes reuse the experiment.
Changing calendar/histogram array sizes rebuilds descriptors while retaining the
parsed topology. Changing BPMN topology or task/resource eligibility requires a
new prepared simulation. Changing a resource calendar does not implicitly
replace the independently configured arrival calendar.

## Validation and timing

Run `python benchmark_native.py --cases 1000 10000 --repeats 5 --output run.json`.
The benchmark records preparation, compilation, native execution, capture
handoff and reporting separately, plus the legacy CSV path. Native execution
includes copying retained dataset values into the C capture allocation; capture
time measures handing those allocations to NumPy. Phase timings overlap with
`execution`/`total`; do not sum every reported field.

Use a fresh process to measure cold compilation. Discard repeat 0 when comparing
warm medians, and avoid concurrent benchmark workloads. The included sequential
fixture is a reproducible example, not a substitute for representative Simod
models and case counts. Run the same script with `--legacy-only` against the
previous revision to compare the CSV path.

The Cimba dependency is pinned to the corresponding implementation commit while
these APIs are under review; use a normal released version once available.

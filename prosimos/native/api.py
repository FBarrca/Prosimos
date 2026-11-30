"""Reusable scenarios and numeric simulation results, independent of CSV output."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from time import perf_counter
from numbers import Integral
from types import MappingProxyType

import cimba as cb
import numpy as np

from prosimos.simulation_properties_parser import parse_datetime
from prosimos.simulation_setup import SimDiffSetup
from .reports import timestamps, micros, report
from .scenario import build, calendar, distribution, day_seconds


def readonly(values):
    values.flags.writeable = False
    return values


@dataclass(frozen=True)
class SimulationResult:
    """Times are int64 microseconds relative to epoch, in dispatch order.

    Event columns: case, node, resource, enabled, start, end, duration, batch,
    worked. IDs index nodes/resources; resource -1 denotes a timer. Detailed
    attributes remain available through the legacy detailed result API.
    """

    epoch: object
    mode: str
    times: np.ndarray
    rows: np.ndarray | None
    nodes: tuple
    resources: tuple
    summary: object
    warnings: np.ndarray
    routing_warnings: np.ndarray
    timings: object


class PreparedSimulation:
    """Parse once and reuse the native experiment across evaluations.

    Instances are intended for sequential use. Run overrides never modify a
    previous result. Reconfigure using parsed distribution/calendar objects;
    changes to array sizes rebuild descriptors but retain the parsed BPMN.
    """

    def __init__(self, bpmn_path, json_path, total_cases, *, starting_at,
                 is_event_added_to_log=False, fixed_arrival_times=None):
        started = perf_counter()
        if isinstance(total_cases, bool) or not isinstance(total_cases, Integral) or total_cases < 0:
            raise ValueError("total_cases must be nonnegative")
        self.setup = SimDiffSetup(bpmn_path, json_path, is_event_added_to_log, total_cases)
        self.setup.start_datetime = parse_datetime(starting_at, True)
        self.fixed = None if fixed_arrival_times is None else tuple(fixed_arrival_times)
        self.model = build(self.setup, self.fixed, compact=True)
        self.model.compact = True
        self.model.include_timers = is_event_added_to_log
        self.experiment = cb.Experiment(self.model)
        self.bindings = {}
        self.nodes = tuple(self.setup.bpmn_graph.element_info)
        self.resources = tuple(self.setup.resources_map)
        self.preparation_seconds = perf_counter() - started

    def configure(self, *, task_durations=None, resource_calendars=None, arrival_distribution=None):
        """Update parsed DurationDistribution/HistogramDistribution or RCalendar values.

        task_durations maps (task_id, resource_id) to distributions;
        resource_calendars maps resource_id to its calendar. This does not change
        task/resource eligibility, BPMN topology, or other scenario semantics.
        """
        changes = []
        for (task, resource), spec in (task_durations or {}).items():
            node = self.model.nodes[self.nodes.index(task)]
            index = list(self.setup.task_resource[task]).index(resource)
            changes.append((node.services[index], distribution(spec)))
        for resource, spec in (resource_calendars or {}).items():
            index = self.resources.index(resource)
            changes.append((self.model.shifts[index], calendar(spec)))
        if arrival_distribution is not None:
            changes.append((self.model.gap, distribution(arrival_distribution)))
        resize = False
        for old, new in changes:
            for name, value in vars(new).items():
                previous = getattr(old, name)
                if isinstance(value, cb.Array) and value.length != previous.length:
                    resize = True
                setattr(old, name, value)
                self.bindings[old, name] = value
        if resize:
            self.experiment = cb.Experiment(self.model)
            self.bindings.clear()
        # Reports use the same calendars and distributions as the native model.
        for (task, resource), spec in (task_durations or {}).items():
            self.setup.task_resource[task][resource] = deepcopy(spec)
        for resource, spec in (resource_calendars or {}).items():
            # Resource-specific copies avoid changing other resources that shared
            # the original calendar ID.
            key = f"__prepared_{resource}"
            self.setup.calendars_map[key] = deepcopy(spec)
            self.setup.resources_map[resource].calendar_id = key
        if arrival_distribution is not None:
            self.setup.element_probability['arrivalTime'] = deepcopy(arrival_distribution)
        return self

    def run(self, *, seed=0, mode="events", total_cases=None, starting_at=None):
        """Return events, timestamps, summary, or the legacy detailed environment."""
        if mode not in {"events", "timestamps", "summary", "detailed"}:
            raise ValueError("mode must be events, timestamps, summary or detailed")
        if total_cases is not None and (isinstance(total_cases, bool) or not isinstance(total_cases, Integral)):
            raise ValueError("total_cases must be an integer")
        count = self.model.count if total_cases is None else int(total_cases)
        if count < 0 or (self.fixed is not None and count != len(self.fixed)):
            raise ValueError("invalid case count for this scenario")
        epoch = self.setup.start_datetime if starting_at is None else parse_datetime(starting_at, True)
        if mode == "detailed":
            from prosimos.simulation_engine import SimBPMEnv
            from .results import run
            setup = deepcopy(self.setup)
            setup.total_num_cases, setup.start_datetime = count, epoch
            env = SimBPMEnv(setup, None, None)
            run(env, self.fixed, seed=seed)
            return env
        if mode == "summary" and self.setup.model_type == "FUZZY":
            raise ValueError("fuzzy summaries require mode='detailed'")
        started = perf_counter()
        bindings = dict(self.bindings)
        bindings.update({(self.model, 'count'): count,
                         (self.model, 'week_offset'): epoch.weekday() * 86400 + day_seconds(epoch),
                         (self.model, 'capture_mode'): int(mode == 'timestamps')})
        native = self.experiment.run(bindings=bindings, seed=seed, workers=1, on_failure='raise')
        finished = perf_counter()
        view = native[self.model]
        def capture(name):
            return getattr(view, name).trial(0, 0)[1]
        epoch += timedelta(seconds=float(view.start_shift.values[0, 0]))
        rows = capture('rows').reshape(-1, 3 if mode == 'timestamps' else 9)
        if mode == 'timestamps':
            # Reuse the exact datetime-compatible rounding used by CSV reports.
            times = np.empty(rows.shape, dtype=np.int64)
            for j in range(3):
                times[:, j] = _micros_column(rows[:, j])
            event_rows = None
        else:
            times = timestamps(rows)
            event_rows = rows if mode == 'events' else None
        summary = None
        if mode == 'summary':
            from prosimos.simulation_engine import SimBPMEnv
            setup = deepcopy(self.setup)
            setup.total_num_cases, setup.start_datetime = count, epoch
            env = SimBPMEnv(setup, True, None)
            report(env, capture, list(self.nodes), list(self.resources))
            summary = env.log_info
        meta = native.meta
        timings = MappingProxyType(dict(total=perf_counter()-started, execution=finished-started,
                        compile=meta['compile']['wall_time'], native=meta['native_wall_time'],
                        capture=meta['capture_wall_time'], reporting=perf_counter()-finished))
        return SimulationResult(epoch, mode, readonly(times), event_rows, self.nodes,
                self.resources, summary, capture('warnings').reshape(-1, 2),
                capture('routing_warnings').reshape(-1, 2), timings)


from numba import njit


@njit(cache=True)
def _micros_column(values):
    result = np.empty(len(values), dtype=np.int64)
    for i in range(len(values)):
        result[i] = micros(values[i])
    return result

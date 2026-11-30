"""Translate parsed BPMN and scenario data into typed Cimba model fields."""

import math
import sys

import cimba as cb

from prosimos.control_flow_manager import BPMN, EVENT_TYPE
from prosimos.histogram_distribution import HistogramDistribution
from prosimos.native import model as m
from prosimos.native.attributes import configure
from prosimos.native.batches import configure as configure_batch
from prosimos.native.multitasking import capacity


def distribution(spec=None):
    result = m.Distribution()
    if spec is None:
        return result
    if isinstance(spec, HistogramDistribution):
        if not spec.cdf or len(spec.cdf) != len(spec.bin_midpoints):
            raise ValueError("Histogram probabilities and midpoints must have the same nonzero length")
        result.kind = int(m.Law.HISTOGRAM)
        result.cdf = cb.Array(spec.cdf)
        result.values = cb.Array(spec.bin_midpoints)
        return result
    result.kind = int(m.Law[spec.type.value.upper()])
    result.mean = float(spec.mean or 0)
    result.variance = float(spec.var or 0)
    result.std = float(spec.std or 0)
    result.low = float(spec.min or 0)
    result.high = math.inf if spec.max is None else float(spec.max)
    return result


def day_seconds(dt):
    return dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6


def calendar(spec):
    result = m.Calendar()
    shifts = []
    if hasattr(spec, "work_intervals"):
        for day, intervals in spec.work_intervals.items():
            for interval in intervals:
                begin = 86400 * day + day_seconds(interval.start)
                if interval.duration > 0:
                    shifts.append((begin, begin + interval.duration, 1.0))
    else:
        avail, workload = spec.availability_calendar, spec.workload_ratio
        size = avail.granule_size * 60
        for day in range(7):
            for i, p in enumerate(avail.probability_intervals[day]):
                q = workload.probability_intervals[day][i]
                if p or q:
                    begin = day * 86400 + i * size
                    shifts.append((begin, begin + size, 1 - (1 - p) * (1 - q)))
    if not shifts:
        raise ValueError(f"Calendar {spec.calendar_id} has no available shifts")
    begin, end, prob = zip(*sorted(shifts))
    result.begin, result.end, result.probability = map(cb.Array, (begin, end, prob))
    result.deterministic = all(p == 1.0 for p in prob)
    cumulative = [0.0]
    for a, b in zip(begin, end):
        cumulative.append(cumulative[-1] + b - a)
    result.cumulative = cb.Array(cumulative)
    return result


def build(setup, fixed=None, *, compact=False):
    graph = setup.bpmn_graph
    nodes = {key: i for i, key in enumerate(graph.element_info)}
    arcs = {key: i for i, key in enumerate(graph.flow_arcs)}
    resources = {key: i for i, key in enumerate(setup.resources_map)}
    simple = (
        compact
        and fixed is None
        and setup.model_type != "FUZZY"
        and setup.multitask_info is None
        and not setup.batch_processing
        and not setup.all_attributes.get_all_columns_generated()
        and not setup.prioritisation_rules.all_rules
        and not any(gateway.candidates_list for gateway in setup.gateway_conditions.values())
    )
    model = m.ControlFlowSimulation() if simple else m.Simulation()
    kinds = {
        BPMN.TASK: m.TASK,
        BPMN.START_EVENT: m.START,
        BPMN.END_EVENT: m.END,
        BPMN.INTERMEDIATE_EVENT: m.TIMER,
        BPMN.EXCLUSIVE_GATEWAY: m.XOR,
        BPMN.INCLUSIVE_GATEWAY: m.OR,
        BPMN.PARALLEL_GATEWAY: m.AND,
        BPMN.EVENT_BASED_GATEWAY: m.RACE,
    }
    model.nodes = []
    for key, info in graph.element_info.items():
        node = m.Node()
        node.kind = m.TERMINATE if info.event_type == EVENT_TYPE.TERMINATE else kinds[info.type]
        node.incoming = cb.Array([arcs[a] for a in info.incoming_flows])
        node.outgoing = cb.Array([arcs[a] for a in info.outgoing_flows])
        mask = graph.or_join_pred.get(key, (0, 0))[1]
        if mask:
            node.predecessors = cb.Array([i for a, i in arcs.items() if graph.arcs_bitset[a] & mask])
        probs = setup.element_probability.get(key)
        weights = dict(zip(probs.candidates_list, probs.probability_list)) if probs else {}
        node.weights = cb.Array([weights.get(a, 0.0) for a in info.outgoing_flows])
        staff = setup.task_resource.get(key, {})
        if node.kind == m.TASK and not staff:
            raise ValueError(f"Task {key} has no assigned resources")
        node.roles = cb.Array([resources[r] for r in staff])
        node.services = [distribution(d) for d in staff.values()]
        node.timer = distribution((setup.event_distibution or {}).get(key))
        configure_batch(node, setup.batch_processing.get(key))
        model.nodes.append(node)
    model.capacities = [capacity(setup.multitask_info, key) for key in resources]
    model.multitasking = setup.multitask_info is not None
    model.shifts = [calendar(setup.get_resource_calendar(key)) for key in resources]
    model.arrivals = calendar(setup.arrival_calendar)
    model.target = cb.Array([nodes[v] for u, v in graph.flow_arcs.values()])
    model.gap = distribution(setup.element_probability["arrivalTime"])
    model.batch_nodes = cb.Array([nodes[k] for k in setup.batch_processing])
    model.fuzzy = setup.model_type == "FUZZY"
    model.start = nodes[graph.starting_event]
    model.week_offset = setup.start_datetime.weekday() * 86400 + day_seconds(setup.start_datetime)
    model.use_fixed = fixed is not None
    fixed = [] if fixed is None else list(fixed)
    model.count = len(fixed) if model.use_fixed else setup.total_num_cases
    if any(not math.isfinite(t) for t in fixed):
        raise ValueError("Fixed arrival times must be finite")
    model.fixed = cb.Array(fixed)
    model.limit = setup.gateway_execution_limit
    configure(model, setup, nodes, arcs, distribution)
    levels = {rule.priority for rule in setup.prioritisation_rules.all_rules}
    model.lanes = []
    for level in sorted(levels | {0, sys.maxsize}):
        lane = m.PriorityLane()
        lane.level = level
        model.lanes.append(lane)
    for name in (
        "rows",
        "paths",
        "case_starts",
        "attributes",
        "strings_out",
        "intervals",
        "warnings",
        "routing_warnings",
        "final_marks",
        "final_dates",
        "final_priorities",
    ):
        dataset = cb.Dataset()
        dataset.capture()
        setattr(model, name, dataset)
    return model

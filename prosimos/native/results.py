"""Turn completed native trial captures into the existing Prosimos reports."""

import random
from datetime import timedelta
from uuid import uuid4

import cimba as cb
from pix_framework.discovery.resource_calendar_and_performance.crisp.resource_calendar import (
    Interval,
)

from prosimos.control_flow_manager import BPMN
from prosimos.execution_info import TaskEvent, Trace
from prosimos.prioritisation import CasePrioritisation
from prosimos.warning_logger import warning_logger
from prosimos.weekday_helper import CustomDatetimeAndSeconds

from .reports import report
from .scenario import build


def file_report(env, fixed):
    return (
        fixed is None
        and (env.log_writer.file_writter is not None or env.stat_fwriter is not None)
        and (env.stat_fwriter is None or env.sim_setup.model_type != "FUZZY")
    )


def run(env, fixed, *, seed=None):
    setup = env.sim_setup
    compact = file_report(env, fixed)
    model = build(setup, fixed, compact=compact)
    model.compact = compact
    result = cb.Experiment(model, seed=random.getrandbits(63) if seed is None else seed).run(workers=1)
    if result.failed.any():
        raise RuntimeError(f"Cimba simulation failed: {result.failure_reasons[0, 0]}")
    view = result[model]

    def capture(name):
        return getattr(view, name).trial(0, 0)[1]

    setup.start_datetime += timedelta(seconds=float(view.start_shift.values[0, 0]))
    graph = setup.bpmn_graph
    nodes, arcs, staff = (
        list(graph.element_info),
        list(graph.flow_arcs),
        list(setup.resources_map),
    )
    for case, index in capture("warnings").reshape(-1, 2).astype(int):
        warning_logger.add_warning(
            f"Infinite loop was detected in case #{case} on element {nodes[index]}. Case has been terminated"
        )
    for index, kind in capture("routing_warnings").reshape(-1, 2).astype(int):
        key = nodes[index]
        gateway = "XOR" if graph.element_info[key].type == BPMN.EXCLUSIVE_GATEWAY else "OR"
        if kind == 2:
            message = f"{key} more than 1 XOR gateway conditions evaluated to positive result. Scaled probabilities were used."
        elif kind == 1:
            default = setup.gateway_conditions[key].get_default_path()
            message = f"[{gateway}] {key} all conditions evaluated to false. Using default path {default}."
        else:
            message = f"[{gateway}] {key} all conditions evaluated to false and no default path. Using probabilities."
        warning_logger.add_warning(message)
    if model.compact:
        counts = iter(capture("paths").astype(int).tolist())
        stats = graph.simulation_execution_stats
        total_cases = next(counts)
        elements = {
            key: {
                "id": key,
                "name": stats.data[key]["name"],
                "type": stats.data[key]["BPMN_type"],
                "total_usages": next(counts),
                "arcs": {},
            }
            for key in nodes
        }
        for arc, usage in zip(arcs, counts):
            if usage:
                source = graph.flow_arcs[arc][0]
                elements[source]["arcs"][arc] = usage
        stats.stats = {"total_cases": total_cases, "elements": elements}
        report(env, capture, nodes, staff)
        return
    for case, t in enumerate(capture("case_starts")):
        env.log_info.trace_list.append(Trace(case, env.simulation_datetime_from(t)))
    paths = iter(capture("paths").astype(int))
    for case in paths:
        node = graph.element_info[nodes[next(paths)]]
        outgoing = [(arcs[next(paths)], None) for _ in range(next(paths))]
        graph.simulation_execution_stats.update_element_execution(case, node, outgoing)

    strings = []
    chars = iter(capture("strings_out").astype(int))
    for n in chars:
        strings.append("".join(chr(next(chars)) for _ in range(n)))
    attrs = iter(capture("attributes"))
    columns = list(dict.fromkeys(setup.all_attributes.get_all_columns_generated()))
    intervals = iter(capture("intervals").reshape(-1, 3))
    interval = next(intervals, None)
    batch_ids = {}
    graph.all_attributes = {"global": {}}
    for row, (
        case,
        node,
        resource,
        enabled,
        start,
        end,
        duration,
        batch,
        worked,
    ) in enumerate(capture("rows").reshape(-1, 9)):
        case, task = int(case), nodes[int(node)]
        resource = staff[int(resource)] if resource >= 0 else None
        event = TaskEvent(case, task, resource)
        event.batch_id = None
        if batch >= 0:
            if batch not in batch_ids:
                batch_ids[batch] = str(uuid4())
            event.batch_id = batch_ids[batch]
        event.enabled_at, event.started_at, event.completed_at = enabled, start, end
        event.enabled_datetime = env.simulation_datetime_from(enabled)
        event.started_datetime = env.simulation_datetime_from(start)
        event.completed_datetime = env.simulation_datetime_from(end)
        event.real_duration, event.ideal_duration = end - start, duration
        event.idle_time = event.real_duration - duration
        event.waiting_time = start - enabled
        event.idle_cycle_time, event.idle_processing_time = end - enabled, end - start
        event.cycle_time, event.processing_time = (
            event.waiting_time + duration,
            duration,
        )
        cost = 0.0
        if resource is None:
            event.type = BPMN.INTERMEDIATE_EVENT
            event.cycle_time = event.processing_time = event.idle_cycle_time = event.idle_processing_time = (
                0.0
            )
        else:
            cost = setup.resources_map[resource].cost_per_hour
            env.sim_resources[resource].allocated_tasks += 1
            env.sim_resources[resource].worked_time += worked
        while interval is not None and interval[0] == row:
            event.worked_intervals.append(
                Interval(
                    env.simulation_datetime_from(interval[1]),
                    env.simulation_datetime_from(interval[2]),
                )
            )
            interval = next(intervals, None)
        case_attrs = graph.all_attributes.setdefault(case, {})
        for name in columns:
            kind, number = int(next(attrs)), next(attrs)
            value = number
            if kind == 0:
                value = None
            elif kind == 2:
                value = strings[int(number)]
            elif kind == 3:
                value = bool(number)
            elif kind == 4:
                value = (number, next(attrs))
            target = (
                graph.all_attributes["global"]
                if name in setup.all_attributes.global_definitions.attributes
                else case_attrs
            )
            target[name] = value
        env.log_info.add_event_info(case, event, cost)
        if resource is not None or setup.is_event_added_to_log:
            env.log_writer.add_csv_row(env.get_csv_row_data(event))
        env.executed_events += 1

    if model.use_fixed:
        env.all_process_states = {case: setup.initial_state() for case in range(model.count)}
        for case, arc, count in capture("final_marks").reshape(-1, 3).astype(int):
            state = env.all_process_states[case]
            state.tokens[arcs[arc]] = count
            state.state_mask |= graph.arcs_bitset[arcs[arc]]
        for case, node, t in capture("final_dates").reshape(-1, 3):
            graph.last_datetime[nodes[int(node)]][int(case)] = CustomDatetimeAndSeconds(
                t, env.simulation_datetime_from(t)
            )
        priorities = {
            case: model.lanes[level].level
            for case, level in enumerate(capture("final_priorities").astype(int))
        }
        case_attributes = {
            case: {
                attr.name: graph.get_all_attributes(case).get(attr.name)
                for attr in setup.case_attributes.attributes
            }
            for case in priorities
        }
        env.case_prioritisation = CasePrioritisation(
            model.count,
            setup.case_attributes,
            setup.prioritisation_rules,
            assigned=(case_attributes, priorities),
        )

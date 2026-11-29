"""Build file reports directly from numeric trial captures."""

from datetime import timedelta
from uuid import uuid4

import numpy as np
from numba import njit

from prosimos.simulation_stats_calculator import KPIMap

from .event_csv import write_clock, write_standard
from .scenario import day_seconds

DAY = 86_400_000_000
SECOND = 1_000_000


@njit(cache=True)
def micros(seconds):
    # Match datetime.timedelta's rounding of the fractional part, including ties.
    whole = int(seconds)
    return whole * SECOND + round((seconds - whole) * SECOND)


@njit(cache=True)
def timestamps(rows):
    times = np.empty((len(rows), 3), dtype=np.int64)
    for i in range(len(rows)):
        for j in range(3):
            times[i, j] = micros(rows[i, 3 + j])
    return times


@njit(cache=True)
def time_strings(times, midnight):
    # Dates and zone offsets are shared across events. Format the time of day once
    # per distinct timestamp, in the same six-digit precision as the CSV API.
    result = np.empty((len(times), 15), dtype=np.uint8)
    for i in range(len(times)):
        t = (times[i] + midnight) % DAY
        write_clock(result[i], 0, t)
    return result


def extra_fields(env, capture, rows, keep):
    names = env.sim_setup.all_attributes.get_all_columns_generated()
    unique = list(dict.fromkeys(names))
    positions = [unique.index(name) for name in names if name != "batch_id"]
    chars = iter(capture("strings_out").astype(int))
    words = ["".join(chr(next(chars)) for _ in range(size)) for size in chars]
    values = iter(capture("attributes"))
    batch_ids = {}
    for row, include in zip(rows, keep):
        fields = []
        for _ in unique:
            kind, value = int(next(values)), next(values)
            if kind == 0:
                value = None
            elif kind == 2:
                value = words[int(value)]
            elif kind == 3:
                value = bool(value)
            elif kind == 4:
                value = (value, next(values))
            fields.append(value)
        if include:
            result = [fields[i] for i in positions]
            if env.log_writer.has_batch:
                batch = int(row[7])
                if batch >= 0 and batch not in batch_ids:
                    batch_ids[batch] = str(uuid4())
                result.append(str(batch_ids.get(batch)))
            yield result


def write_events(env, capture, rows, times, nodes, staff):
    writer = env.log_writer.file_writter
    if writer is None or not len(rows):
        return
    keep = (rows[:, 2] >= 0) | bool(env.sim_setup.is_event_added_to_log)
    extras = extra_fields(env, capture, rows, keep) if env.additional_columns else None
    if not keep.all():
        rows, times = rows[keep], times[keep]
    if not len(rows):
        return
    epoch = env.sim_setup.start_datetime
    midnight = micros(day_seconds(epoch))
    activities = np.array([env.sim_setup.bpmn_graph.element_info[key].name for key in nodes], dtype=object)
    resources = np.array(
        [env.sim_setup.resources_map[key].resource_name for key in staff] + ["No assigned resource"],
        dtype=object,
    )
    offset = epoch.strftime("%z")
    fixed_zone = len(offset) == 5 and epoch.tzinfo.utcoffset(None) is not None and epoch.year >= 1000
    if fixed_zone and env.log_time_observer is not None:
        env.log_time_observer(epoch, times[:, 1:])
    if fixed_zone:
        suffix = offset[:3] + ":" + offset[3:]
        if env.log_stream is not None and extras is None:
            write_standard(env.log_stream, rows, times, epoch, midnight, suffix, activities, resources)
            return
    micros_unique, index = np.unique(times.ravel(), return_inverse=True)
    days = (micros_unique + midnight) // DAY
    clocks = time_strings(micros_unique, midnight).view("S15").ravel().tolist()
    dates = {d: (epoch + timedelta(days=int(d))).date().isoformat() for d in np.unique(days)}
    if fixed_zone:
        labels = [dates[d] + " " + clock.decode("ascii") + suffix for d, clock in zip(days, clocks)]
    else:
        from prosimos.simulation_engine import _get_string_from_datetime

        dates_with_time = [epoch + timedelta(microseconds=int(t)) for t in micros_unique]
        labels = [str(t) if t.microsecond else _get_string_from_datetime(t) for t in dates_with_time]
    enabled, started, ended = np.asarray(labels, dtype=object)[index].reshape(-1, 3).T
    base = zip(
        rows[:, 0].astype(int).tolist(),
        activities[rows[:, 1].astype(int)],
        enabled,
        started,
        ended,
        resources[rows[:, 2].astype(int)],
    )
    writer.writerows(base if extras is None else ((*row, *fields) for row, fields in zip(base, extras)))


def calendar_table(setup, staff):
    calendars = []
    for resource in staff:
        calendar = setup.get_resource_calendar(resource)
        calendars.append(
            [
                [(micros(day_seconds(v.start)), micros(v.duration)) for v in calendar.work_intervals[day]]
                for day in range(7)
            ]
        )
    limits = np.zeros((len(staff), 8), dtype=np.int64)
    shifts = []
    for r, calendar in enumerate(calendars):
        for day, intervals in enumerate(calendar):
            limits[r, day] = len(shifts)
            shifts.extend(intervals)
        limits[r, 7] = len(shifts)
    return limits, np.array(shifts, dtype=np.int64).reshape(-1, 2)


@njit(cache=True)
def working_intervals(output, start, end, week, resource, limits, shifts):
    # Preserve the CalendarIterator sequence used by Prosimos' crisp KPI reports.
    weekday = ((start + week) // DAY) % 7
    clock = (start + week) % DAY
    first, stop = limits[resource, weekday], limits[resource, weekday + 1]
    if first == stop:
        raise ValueError("Task starts on a day without calendar shifts")
    idx = first - 1
    shift = first
    while shifts[shift, 0] + shifts[shift, 1] < clock and idx < stop - 1:
        idx += 1
        shift = idx
    a = start
    b = start + shifts[shift, 0] + shifts[shift, 1] - clock
    while b < end:
        output.append((a, b))
        idx += 1
        pause = 0
        if idx >= stop:
            pause = DAY - shifts[idx - 1].sum()
            weekday = (weekday + 1) % 7
            while limits[resource, weekday] == limits[resource, weekday + 1]:
                pause += DAY
                weekday = (weekday + 1) % 7
            idx = limits[resource, weekday]
            stop = limits[resource, weekday + 1]
            pause += shifts[idx, 0]
        elif idx > limits[resource, weekday]:
            pause = shifts[idx, 0] - shifts[idx - 1].sum()
        a = b + pause
        b = a + shifts[idx, 1]
    if a <= end:
        output.append((a, end))


@njit(cache=True)
def interval_total(intervals):
    # Stable order for equal starts, matching sum_interval_union in LogInfo.
    if not intervals:
        return 0
    previous_end = intervals[0][0]
    total = 0
    for start, end in intervals:
        if start < previous_end:
            break
        total += end - start
        previous_end = end
    else:
        return total
    order = np.argsort(np.array([i[0] for i in intervals]), kind="mergesort")
    total = 0
    for k in range(len(order)):
        a, b = intervals[order[k]]
        total += b - a
        for j in range(k - 1, -1, -1):
            _left, right = intervals[order[j]]
            if a >= right:
                break
            b = min(b, right)
            if j == 0 or intervals[order[j - 1]][1] <= a:
                total -= b - a
                break
    return total


@njit(cache=True)
def case_metrics(rows, times, arrivals, order, week, limits, shifts):
    result = np.zeros((len(arrivals), 6))
    cursor = 0
    for case in range(len(arrivals)):
        arrival = micros(arrivals[case])
        finish = arrival
        waiting = [(0, 0) for _ in range(0)]
        processing = [(0, 0) for _ in range(0)]
        working = [(0, 0) for _ in range(0)]
        while cursor < len(order) and rows[order[cursor], 0] == case:
            row = order[cursor]
            enabled, start, end = times[row]
            finish = max(finish, end)
            waiting.append((enabled, start))
            processing.append((start, end))
            r = int(rows[row, 2])
            if r >= 0:
                working_intervals(working, start, end, week, r, limits, shifts)
            cursor += 1
        cycle = finish - arrival
        occupied = interval_total(processing)
        work = interval_total(working)
        idle = occupied - work
        result[case] = np.array((cycle - idle, work, cycle, occupied, interval_total(waiting), idle)) / SECOND
    return result


def summarize(metric, values):
    values = values[values >= 0]
    if len(values):
        total = values.cumsum()[-1]
        metric.set_values(values.min(), values.max(), total / len(values), total, len(values))


def report(env, capture, nodes, staff):
    info = env.log_info
    setup = env.sim_setup
    rows = capture("rows").reshape(-1, 9)
    times = timestamps(rows)
    write_events(env, capture, rows, times, nodes, staff)
    if env.stat_fwriter is None:
        return
    case_starts = capture("case_starts")
    info.summary_case_count = len(case_starts)
    if len(rows):
        info.started_at = setup.start_datetime + timedelta(microseconds=int(times[:, 1].min()))
        info.ended_at = setup.start_datetime + timedelta(microseconds=int(times[:, 2].max()))
    for r, name in enumerate(staff):
        worked = rows[rows[:, 2] == r, 8]
        if len(worked):
            env.sim_resources[name].worked_time = worked.cumsum()[-1]
            env.sim_resources[name].allocated_tasks = len(worked)
    ids, first = np.unique(rows[:, 1], return_index=True)
    rates = np.array([setup.resources_map[key].cost_per_hour for key in staff] + [0])
    for i in ids[np.argsort(first)]:
        sample = rows[rows[:, 1] == i]
        resource = sample[:, 2].astype(int)
        enabled, start, end, duration = sample[:, 3:7].T
        waiting = start - enabled
        real = end - start
        task = resource >= 0
        metrics = KPIMap()
        info.task_exec_info[nodes[int(i)]] = metrics
        for field, values in (
            ("waiting_time", waiting),
            ("processing_time", duration * task),
            ("idle_time", real - duration),
            ("cycle_time", (waiting + duration) * task),
            ("idle_processing_time", real * task),
            ("idle_cycle_time", (end - enabled) * task),
            ("cost", rates[resource] * duration * task / 3600),
        ):
            summarize(getattr(metrics, field), values)
    limits, shifts = calendar_table(setup, staff)
    week = setup.start_datetime.weekday() * DAY + micros(day_seconds(setup.start_datetime))
    totals = case_metrics(
        rows,
        times,
        case_starts,
        np.argsort(rows[:, 0], kind="stable"),
        week,
        limits,
        shifts,
    )
    info.process_summary = KPIMap()
    for name, values in zip(
        (
            "cycle_time",
            "processing_time",
            "idle_cycle_time",
            "idle_processing_time",
            "waiting_time",
            "idle_time",
        ),
        totals.T,
    ):
        summarize(getattr(info.process_summary, name), values)

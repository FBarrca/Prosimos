"""Compiled Cimba model for Prosimos BPMN simulations."""

import heapq
import math
from collections import namedtuple

import cimba as cb
from cimba.calendars import WorkingCalendar
import numpy as np
from numba import njit, types
from numba.typed import Dict

from .agenda import PriorityLane, first_lane, pop, put
from .batches import BatchRule, multiplier, release_batches
from .expressions import Program, evaluate, truth
from .multitasking import Capacity
from .sampling import Law, sample

START, END, TASK, TIMER, XOR, AND, OR, RACE, TERMINATE = range(9)
WEEK = 604800.0


# Numba types for the records held by Cimba's priority lanes.
_TIME_KEY = types.Tuple((types.int64, types.float64))
_QUEUE_ENDS = types.UniTuple(types.int64, 2)
_EVENT = types.UniTuple(types.int64, 3)
_MEMBER = types.Tuple((types.int64, types.float64, types.int64))
_MEMBERS = types.ListType(_MEMBER)


TrialState = namedtuple(
    "TrialState",
    "agenda marks last visits priorities attributes strings waiting batches sizes node_counts arc_counts seen",
)


class Distribution(cb.Model):
    kind: int = 0
    mean: float = 0.0
    variance: float = 0.0
    std: float = 0.0
    low: float = 0.0
    high: float = math.inf
    cdf: cb.Array[float] = cb.Array(0)
    values: cb.Array[float] = cb.Array(0)

    @cb.function
    def draw(self) -> float:
        if self.kind == Law.HISTOGRAM:
            u = cb.random.uniform()
            for i in range(len(self.cdf)):
                if u < self.cdf[i]:
                    return self.values[i]
            return self.values[len(self.values) - 1]
        return sample(self.kind, self.mean, self.variance, self.std, self.low, self.high)


class Calendar(WorkingCalendar):
    # Non-overlapping shifts in seconds from Monday midnight.
    begin: cb.Array[float]
    end: cb.Array[float]
    probability: cb.Array[float]
    deterministic: bool = False

    @cb.function
    def shift(self, when: float) -> int:
        pos = when % WEEK
        lo, hi = 0, len(self.end)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.end[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @cb.function
    def work(self, when: float, duration: float) -> float:
        if self.deterministic:
            return self.add_work(when, duration)
        week = math.floor(when / WEEK) * WEEK
        i = self.shift(when)
        while True:
            if i == len(self.end):
                i = 0
                week += WEEK
            start = max(when, week + self.begin[i])
            end = week + self.end[i]
            p = self.probability[i]
            if p >= 1 or cb.random.uniform() < p:
                if duration <= end - start:
                    return start + duration
                duration -= end - start
            i += 1


class Node(cb.Model):
    kind: int = START
    incoming: cb.Array[int]
    outgoing: cb.Array[int]
    predecessors: cb.Array[int] = cb.Array(0)
    weights: cb.Array[float]
    updates: cb.Array[int] = cb.Array(0)
    tests: cb.Array[int] = cb.Array(0)
    default_arc: int = -1
    batch_kind: int = 0
    batch_rules: list[BatchRule]
    batch_size: cb.Input[int] = cb.inputs.dist.categorical([1], [1.0])
    solo_probability: float = 0.0
    duration_sizes: cb.Array[int] = cb.Array(0)
    coefficients: cb.Array[float] = cb.Array(0)
    roles: cb.Array[int]
    services: list[Distribution]
    timer: Distribution


class Simulation(cb.Model):
    nodes: list[Node]
    lanes: list[PriorityLane]
    shifts: list[Calendar]
    capacities: list[Capacity]
    multitasking: bool = False
    arrivals: Calendar
    gap: Distribution
    fuzzy: bool = False
    intervals: cb.Dataset
    start_shift: cb.Output[float]
    count: int = 0
    start: int = 0
    week_offset: float = 0.0
    limit: int = 1000
    fixed: cb.Array[float]
    use_fixed: bool = False
    target: cb.Array[int]
    programs: list[Program]
    draws: list[Distribution]
    slots: cb.Array[int]
    lengths: cb.Array[int]
    dictionary: cb.Array[int]
    global_slots: cb.Array[bool]
    globals_init: cb.Array[int]
    cases_init: cb.Array[int]
    on_first: cb.Array[int]
    priorities: cb.Array[int]
    levels: cb.Array[int]
    attributes: cb.Dataset
    strings_out: cb.Dataset
    batch_nodes: cb.Array[int]
    rows: cb.Dataset
    final_marks: cb.Dataset
    final_dates: cb.Dataset
    final_priorities: cb.Dataset
    warnings: cb.Dataset
    routing_warnings: cb.Dataset
    compact: bool = False
    capture_mode: int = 0
    include_timers: bool = False
    paths: cb.Dataset
    case_starts: cb.Dataset

    @cb.process
    def simulate(self):
        align_arrivals(self)
        count = self.count
        strings = ["" for _ in range(0)]
        pos = 0
        for i in range(len(self.lengths)):
            word = ""
            for j in range(self.lengths[i]):
                word += chr(self.dictionary[pos])
                pos += 1
            strings.append(word)
        state = [[(0, 0.0, "", 0.0) for _ in range(len(self.global_slots))] for _ in range(count + 1)]
        case_priority = np.full(count, 9223372036854775807, dtype=np.int64)
        started = np.zeros(count, dtype=np.bool_)
        update(self, state, count, strings, self.globals_init)
        marks = np.zeros((count, len(self.target)), dtype=np.int64)
        last = np.full((count, len(self.nodes)), -np.inf)
        visits = np.zeros((count, len(self.nodes)), dtype=np.int64)
        available = np.zeros(len(self.shifts))
        busy_until = np.zeros(len(self.shifts))
        busy_count = np.zeros(len(self.shifts), dtype=np.int64)
        order = np.zeros(len(self.shifts), dtype=np.int64)
        for r in range(len(self.shifts)):
            available[r] = self.shifts[r].work(self.week_offset, 0.0) - self.week_offset

        # Prosimos dispatches case priority before enabled time. The sequence
        # number preserves insertion order when both keys compare equal.
        groups = Dict.empty(_TIME_KEY, _QUEUE_ENDS)
        entries = Dict.empty(types.int64, _EVENT)
        agenda = groups, entries
        waiting = [[(0.0, 0) for _ in range(0)] for _ in range(len(self.nodes))]
        batches = Dict.empty(types.int64, _MEMBERS)
        sizes = np.ones(len(self.nodes), dtype=np.int64)
        for j in range(len(self.batch_nodes)):
            i = self.batch_nodes[j]
            sizes[i] = self.nodes[i].batch_size.next()
        trial = TrialState(
            agenda,
            marks,
            last,
            visits,
            case_priority,
            state,
            strings,
            waiting,
            batches,
            sizes,
            np.zeros(len(self.nodes), dtype=np.int64),
            np.zeros(len(self.target), dtype=np.int64),
            np.zeros(count, dtype=np.bool_),
        )
        serial = 0
        arrival = 0.0
        for case in range(count):
            update(self, state, case, strings, self.cases_init)
            if len(self.priorities):
                values = snapshot(self, state, case)
                for i in range(len(self.priorities)):
                    if truth(evaluate(self.programs[self.priorities[i]], values, strings, self.draws)):
                        case_priority[case] = self.levels[i]
                        break
            if self.use_fixed:
                arrival = self.fixed[case]
            self.case_starts.record(arrival)
            serial = advance(
                self,
                trial,
                case,
                self.start,
                arrival,
                serial,
            )
            if not self.use_fixed:
                arrival = (
                    self.arrivals.work(self.week_offset + arrival + self.gap.draw(), 0.0) - self.week_offset
                )
        latest = 0.0
        last_completion = 0.0
        row = 0
        allocation = 0
        while True:
            lane = first_lane(self)
            if len(self.batch_nodes):
                final = lane < 0
                horizon = latest if final else self.lanes[lane].earliest
                for j in range(len(self.batch_nodes)):
                    i = self.batch_nodes[j]
                    serial = release_batches(self, trial, i, serial, horizon, final)
                lane = first_lane(self)
            if lane < 0:
                break
            priority, enabled, seq, case, index = pop(self, agenda, lane)
            if enabled > cb.now():
                cb.hold(enabled - cb.now())
            latest = enabled
            node = self.nodes[index]
            batch_id = seq if seq in batches else -1
            members = list(batches.pop(seq)) if batch_id >= 0 else [(priority, enabled, case)]
            best = select_resource(node, available, order, enabled, self.multitasking and batch_id < 0)
            parallel_start = enabled
            for member, (_, reached, case) in enumerate(members):
                if not started[case]:
                    update(self, state, case, strings, self.on_first)
                    started[case] = True
                resource = -1
                start = reached
                if node.kind == TIMER:
                    duration = node.timer.draw()
                    end = reached + duration
                else:
                    resource = node.roles[best]
                    calendar = self.shifts[resource]
                    if member == 0 or node.batch_kind == 1:
                        start = (
                            calendar.work(
                                self.week_offset + max(enabled, reached, available[resource]),
                                0.0,
                            )
                            - self.week_offset
                        )
                        parallel_start = start
                    else:
                        start = max(reached, parallel_start)
                    duration = node.services[best].draw() * multiplier(node, len(members))
                    if node.batch_kind in (2, 3):
                        duration *= len(members)
                    if self.fuzzy:
                        end = fuzzy_work(self, calendar, start, duration, row)
                    else:
                        end = calendar.work(self.week_offset + start, duration) - self.week_offset
                    if self.multitasking and batch_id < 0:
                        if start >= busy_until[resource]:
                            busy_count[resource] = 0
                        busy_count[resource] += 1
                        busy_until[resource] = max(busy_until[resource], end)
                        if self.capacities[resource].can_overlap(
                            end + self.week_offset, busy_count[resource]
                        ):
                            available[resource] = start
                        else:
                            available[resource] = busy_until[resource]
                    else:
                        available[resource] = max(available[resource], end)
                    allocation += 1
                    order[resource] = allocation
                    update(self, state, case, strings, node.updates)
                for slot in range(len(self.global_slots)):
                    owner = count if self.global_slots[slot] else case
                    kind, number, text, second = state[owner][slot]
                    if kind == 2:
                        if text not in strings:
                            strings.append(text)
                        number = float(strings.index(text))
                    self.attributes.record(float(kind))
                    self.attributes.record(number)
                    if kind == 4:
                        self.attributes.record(second)
                worked = duration if member == len(members) - 1 or node.batch_kind != 2 else 0.0
                record_event(self, case, index, resource, reached, start, end, duration, batch_id, worked)
                last_completion = max(last_completion, end)
                row += 1
                serial = advance(
                    self,
                    trial,
                    case,
                    index,
                    end,
                    serial,
                )

        if self.compact:
            record_counts(self, trial)
        if self.use_fixed:
            capture_final_state(self, trial)
        if last_completion > cb.now():
            cb.hold(last_completion - cb.now())
        for text in strings:
            self.strings_out.record(float(len(text)))
            for char in text:
                self.strings_out.record(float(ord(char)))


@njit
def align_arrivals(model):
    model.start_shift = 0.0
    if model.arrivals.work(model.week_offset, 0.0) > model.week_offset:
        shifted = model.arrivals.work(model.week_offset + model.gap.draw(), 0.0)
        model.start_shift = shifted - model.week_offset
        model.week_offset = shifted


@njit
def record_counts(model, trial):
    model.paths.record(float(trial.seen.sum()))
    for usage in trial.node_counts:
        model.paths.record(float(usage))
    for usage in trial.arc_counts:
        model.paths.record(float(usage))


@njit
def capture_final_state(model, trial):
    for case in range(model.count):
        for i in range(len(model.lanes)):
            if model.lanes[i].level == trial.priorities[case]:
                model.final_priorities.record(float(i))
                break
        for arc in range(len(model.target)):
            if trial.marks[case, arc]:
                model.final_marks.record(float(case))
                model.final_marks.record(float(arc))
                model.final_marks.record(float(trial.marks[case, arc]))
        for index in range(len(model.nodes)):
            if trial.last[case, index] != -np.inf:
                model.final_dates.record(float(case))
                model.final_dates.record(float(index))
                model.final_dates.record(trial.last[case, index])


@njit
def select_resource(node, available, order, enabled, multitasking):
    if node.kind == TIMER:
        return -1
    if multitasking:
        free = [i for i in range(len(node.roles)) if available[node.roles[i]] <= enabled]
        if free:
            return free[int(cb.random.uniform() * len(free))]
    best = 0
    for i in range(1, len(node.roles)):
        a, b = node.roles[i], node.roles[best]
        if (available[a], order[a]) < (available[b], order[b]):
            best = i
    return best


@njit
def fuzzy_work(model, calendar, start, remaining, row):
    when = model.week_offset + start
    week = math.floor(when / WEEK) * WEEK
    i = calendar.shift(when)
    while remaining > 0:
        if i == len(calendar.end):
            i = 0
            week += WEEK
        begin = max(when, week + calendar.begin[i])
        end = week + calendar.end[i]
        if cb.random.uniform() < calendar.probability[i]:
            span = min(end - begin, remaining)
            model.intervals.record(float(row))
            model.intervals.record(begin - model.week_offset)
            model.intervals.record(begin + span - model.week_offset)
            when = begin + span
            remaining -= span
        i += 1
    return when - model.week_offset


@njit
def snapshot(model, state, case):
    return [
        state[len(state) - 1 if model.global_slots[i] else case][i] for i in range(len(model.global_slots))
    ]


@njit
def update(model, state, case, strings, indices):
    if len(indices):
        values = snapshot(model, state, case)
        for j in range(len(indices)):
            prog = indices[j]
            i = model.slots[prog]
            row = len(state) - 1 if model.global_slots[i] else case
            program = model.programs[prog]
            state[row][i] = evaluate(program, values, strings, model.draws)
            if program.markov:
                values[i] = state[row][i]


@njit
def is_enabled(node, tokens):
    have = 0
    for i in range(len(node.incoming)):
        have += tokens[node.incoming[i]] > 0
    if node.kind == XOR or node.kind == RACE:
        return have > 0
    if node.kind == OR and have and have != len(node.incoming):
        for i in range(len(node.predecessors)):
            if tokens[node.predecessors[i]]:
                return False
        return True
    return have == len(node.incoming)


@njit
def select_flows(model, index, trial, case):
    node = model.nodes[index]
    count = len(node.outgoing)
    if node.kind in (OR, XOR) and len(node.tests):
        values = snapshot(model, trial.attributes, case)
        strings = trial.strings
        eligible = []
        for i in range(count):
            rule = node.tests[i]
            if (rule == -1 and node.kind == XOR) or (
                rule >= 0 and truth(evaluate(model.programs[rule], values, strings, model.draws))
            ):
                eligible.append(i)
        if eligible:
            if node.kind == OR:
                return [
                    node.outgoing[i]
                    for i in range(count)
                    if i in eligible or (node.tests[i] == -1 and cb.random.uniform() < node.weights[i])
                ]
            if len(eligible) == 1:
                return [node.outgoing[eligible[0]]]
            model.routing_warnings.record(float(index))
            model.routing_warnings.record(2.0)
            draw = cb.random.uniform() * sum([node.weights[i] for i in eligible])
            for i in eligible:
                draw -= node.weights[i]
                if draw <= 0:
                    return [node.outgoing[i]]
            return [node.outgoing[eligible[-1]]]
        model.routing_warnings.record(float(index))
        model.routing_warnings.record(float(int(node.default_arc >= 0)))
        if node.default_arc >= 0:
            return [node.default_arc]
    return unconditional_flows(model, index, trial, case)


@njit
def unconditional_flows(model, index, trial, case):
    node = model.nodes[index]
    count = len(node.outgoing)
    if node.kind == RACE:
        times = [model.nodes[model.target[node.outgoing[i]]].timer.draw() for i in range(count)]
        shortest = min(times)
        tied = [i for i in range(count) if times[i] == shortest]
        return [node.outgoing[tied[int(cb.random.uniform() * len(tied))]]]
    if node.kind == OR:
        flows = [node.outgoing[i] for i in range(count) if cb.random.uniform() < node.weights[i]]
        if flows:
            return flows
    if node.kind in (XOR, OR):
        draw = cb.random.uniform()
        for i in range(count - 1):
            draw -= node.weights[i]
            if draw < 0:
                return [node.outgoing[i]]
        return [node.outgoing[count - 1]]
    return [node.outgoing[i] for i in range(count)]


@njit
def enqueue_task(model, trial, case, target, enabled, serial):
    node = model.nodes[target]
    if node.batch_kind and (trial.waiting[target] or cb.random.uniform() >= node.solo_probability):
        trial.waiting[target].append((enabled, case))
        trial.waiting[target].sort()
        return release_batches(model, trial, target, serial, enabled, False)
    priority = 0 if node.kind == TIMER else trial.priorities[case]
    put(model, trial.agenda, priority, enabled, serial + 1, case, target)
    return serial + 1


@njit
def enqueue_flow_task(model, trial, case, target, enabled, serial):
    priority = int(model.nodes[target].kind != TIMER)
    heapq.heappush(trial.agenda, (priority, enabled, serial + 1, case, target))
    return serial + 1


@njit
def advance(model, trial, case, first, completed, serial, route=select_flows, enqueue=enqueue_task):
    tokens = trial.marks[case]
    trial.last[case, first] = max(trial.last[case, first], completed)
    ready = [(first, trial.last[case, first])]
    head = 0
    while head < len(ready):
        index, enabled = ready[head]
        head += 1
        node = model.nodes[index]
        trial.visits[case, index] += 1
        if node.kind == TERMINATE:
            tokens[:] = 0
        else:
            for i in range(len(node.incoming)):
                arc = node.incoming[i]
                if tokens[arc] > 0:
                    tokens[arc] -= 1
        if len(node.outgoing) > 1 and trial.visits[case, index] > model.limit:
            model.warnings.record(float(case))
            model.warnings.record(float(index))
            break
        count = len(node.outgoing)
        if count > 1:
            flows = route(model, index, trial, case)
            count = len(flows)
            for i in range(count - 1, 0, -1):
                j = int(cb.random.uniform() * (i + 1))
                flows[i], flows[j] = flows[j], flows[i]
        if model.compact:
            trial.seen[case] = True
            trial.node_counts[index] += 1
        else:
            for value in (case, index, count):
                model.paths.record(float(value))
        for i in range(count):
            arc = node.outgoing[0] if len(node.outgoing) == 1 else flows[i]
            if model.compact:
                trial.arc_counts[arc] += 1
            else:
                model.paths.record(float(arc))
            tokens[arc] += 1
            target = model.target[arc]
            t = max(enabled, trial.last[case, target])
            trial.last[case, target] = t
            successor = model.nodes[target]
            if is_enabled(successor, tokens):
                if successor.kind in (TASK, TIMER):
                    serial = enqueue(model, trial, case, target, t, serial)
                else:
                    ready.append((target, t))
    return serial


# The compact traversal only needs token counts, event times and usage counters.
FlowTrial = namedtuple("FlowTrial", "agenda marks last visits node_counts arc_counts seen")


class ControlFlowSimulation(Simulation):
    """Compact crisp-calendar reports without data rules, batching or multitasking."""

    @cb.process
    def simulate(self):
        align_arrivals(self)
        count = self.count
        agenda = [(0, 0.0, 0, 0, 0) for _ in range(0)]
        trial = FlowTrial(
            agenda,
            np.zeros((count, len(self.target)), dtype=np.int64),
            np.full((count, len(self.nodes)), -np.inf),
            np.zeros((count, len(self.nodes)), dtype=np.int64),
            np.zeros(len(self.nodes), dtype=np.int64),
            np.zeros(len(self.target), dtype=np.int64),
            np.zeros(count, dtype=np.bool_),
        )
        available = np.empty(len(self.shifts))
        order = np.zeros(len(self.shifts), dtype=np.int64)
        for r in range(len(available)):
            available[r] = self.shifts[r].work(self.week_offset, 0.0) - self.week_offset
        serial = 0
        arrival = 0.0
        for case in range(count):
            self.case_starts.record(arrival)
            serial = advance(self, trial, case, self.start, arrival, serial, unconditional_flows, enqueue_flow_task)
            arrival = self.arrivals.work(self.week_offset + arrival + self.gap.draw(), 0.0) - self.week_offset

        allocation = 0
        last_completion = 0.0
        while agenda:
            priority, reached, sequence, case, index = heapq.heappop(agenda)
            if reached > cb.now():
                cb.hold(reached - cb.now())
            node = self.nodes[index]
            resource = -1
            start = reached
            if node.kind == TIMER:
                duration = node.timer.draw()
                end = start + duration
            else:
                best = select_resource(node, available, order, reached, False)
                resource = node.roles[best]
                calendar = self.shifts[resource]
                start = calendar.work(self.week_offset + max(reached, available[resource]), 0.0) - self.week_offset
                duration = node.services[best].draw()
                end = calendar.work(self.week_offset + start, duration) - self.week_offset
                available[resource] = max(available[resource], end)
                allocation += 1
                order[resource] = allocation
            record_event(self, case, index, resource, reached, start, end, duration, -1, duration)
            last_completion = max(last_completion, end)
            serial = advance(self, trial, case, index, end, serial, unconditional_flows, enqueue_flow_task)
        record_counts(self, trial)
        if last_completion > cb.now():
            cb.hold(last_completion - cb.now())


@njit
def record_event(model, case, node, resource, enabled, start, end, duration, batch, worked):
    if model.capture_mode == 1:
        if resource >= 0 or model.include_timers:
            model.rows.record_many((enabled, start, end))
    else:
        model.rows.record_many((float(case), float(node), float(resource), enabled,
                                start, end, duration, float(batch), worked))

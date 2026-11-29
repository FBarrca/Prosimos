"""Batch formation and firing times in the compiled trial."""

import math

import cimba as cb
from numba import njit
from numba.typed import List

from .agenda import put


class BatchRule(cb.Model):
    size_required: bool = False
    minimum: int = 2
    maximum: int = 9223372036854775807
    weekday: int = -1
    opening: float = 0.0
    closing: float = 86400.0
    timed: bool = False
    ready_low: float = -1.0
    ready_high: float = -1.0
    oldest_low: float = -1.0
    oldest_high: float = -1.0


def configure(node, spec):
    node.batch_rules = []
    if spec is None:
        return
    node.batch_kind = {"Sequential": 1, "Parallel": 2, "Concurrent": 3}[spec.type.value]
    node.batch_size = cb.inputs.dist.categorical(spec.possible_options, spec.probabilities)
    node.solo_probability = sum(p for k, p in zip(spec.possible_options, spec.probabilities) if k == 1)
    sizes = sorted(spec.duration_distribution)
    node.duration_sizes = cb.Array(sizes)
    node.coefficients = cb.Array([spec.duration_distribution[k] for k in sizes])
    if not spec.are_rules_discovered:
        return
    for group in spec.firing_rules.rules:
        rule = BatchRule()
        for atom in group.rules:
            key, op, x = atom.variable1, atom.operator, atom.value2
            if key == "size":
                rule.size_required = True
                if op in ("=", ">", ">="):
                    rule.minimum = int(x) + (op == ">")
                if op in ("=", "<", "<="):
                    rule.maximum = int(x) - (op == "<")
            elif key == "week_day":
                rule.weekday = [
                    "monday",
                    "tuesday",
                    "wednesday",
                    "thursday",
                    "friday",
                    "saturday",
                    "sunday",
                ].index(x.lower())
                rule.timed = True
            elif key == "daily_hour":
                t = x.hour * 3600 + x.minute * 60 + x.second
                if op in ("=", ">=", ">"):
                    rule.opening = t
                if op in ("=", "<=", "<"):
                    rule.closing = t + (1 if op != "<" else 0)
                rule.timed = True
        if group.ready_wt_boundaries:
            rule.ready_low, rule.ready_high = group.ready_wt_boundaries
        if group.large_wt_boundaries:
            rule.oldest_low, rule.oldest_high = group.large_wt_boundaries
        node.batch_rules.append(rule)


@njit
def calendar_time(rule, earliest, offset):
    absolute = earliest + offset
    day = math.floor(absolute / 86400)
    for d in range(day, day + 9):
        if rule.weekday >= 0 and d % 7 != rule.weekday:
            continue
        start = d * 86400 + rule.opening
        if rule.weekday >= 0 and rule.opening == 0:
            start += offset % 1.0
        t = max(absolute, start)
        if t < d * 86400 + rule.closing:
            return t - offset
    return math.inf


@njit
def formation(node, waiting, offset, size, horizon, final):
    first = waiting[0][0]
    best, take = math.inf, 0
    expired = False
    if not len(node.batch_rules) and len(waiting) >= size:
        return waiting[size - 1][0], size
    for j in range(len(node.batch_rules)):
        rule = node.batch_rules[j]
        has_wait = rule.ready_low >= 0 or rule.oldest_low >= 0
        minimum = 1 if has_wait and not rule.size_required else rule.minimum
        if rule.oldest_high >= 0 and horizon - first > rule.oldest_high:
            expired = True
        for k in range(minimum, min(len(waiting), rule.maximum) + 1):
            last = waiting[k - 1][0]
            t = last
            if rule.ready_low >= 0:
                t = max(t, last + (rule.ready_high if k == 1 else rule.ready_low))
            if rule.oldest_low >= 0:
                t = max(t, first + (rule.oldest_high + 1 if k == 1 else rule.oldest_low))
            if rule.timed:
                t = calendar_time(rule, t, offset)
            if k < len(waiting) and k < rule.maximum and waiting[k][0] <= t:
                continue
            if t < best:
                best, take = t, k
            break
    if expired and take == 0 and not final:
        reached = sum([item[0] <= horizon for item in waiting])
        return horizon, reached
    if final and take == 0:
        return max(waiting[-1][0], horizon), len(waiting)
    return best, take


@njit
def release_batches(model, trial, index, serial, horizon, final):
    queue = trial.waiting[index]
    node = model.nodes[index]
    while queue:
        t, n = formation(node, queue, model.week_offset, trial.sizes[index], horizon, final)
        if not n or (not final and t > horizon):
            break
        members = sorted([(trial.priorities[case], enabled, case) for enabled, case in queue[:n]])
        del queue[:n]
        serial += 1
        trial.batches[serial] = List(members)
        priority, _, case = members[0]
        put(model, trial.agenda, priority, t, serial, case, index)
        if not len(node.batch_rules):
            trial.sizes[index] = node.batch_size.next()
    return serial


@njit
def multiplier(node, count):
    if count == 1:
        return 1.0
    closest, coefficient = math.inf, 1.0
    for i in range(len(node.duration_sizes)):
        distance = abs(node.duration_sizes[i] - count)
        if distance < closest:
            coefficient, closest = node.coefficients[i], distance
    return coefficient

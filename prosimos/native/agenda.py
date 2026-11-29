"""Priority-first BPMN dispatch using one native Cimba store per case priority."""

import math

import cimba as cb
import numpy as np
from numba import njit


class PriorityLane(cb.Model):
    level: int = 0
    group_count: int = 0
    earliest: float = math.inf
    times: cb.PriorityStore[float]


@njit
def time_rank(time):
    # Cimba store priorities are signed integers, largest first. IEEE doubles
    # have ordered magnitude bits, so no time rounding or horizon is needed.
    bits = np.float64(time).view(np.int64)
    return -bits if bits >= 0 else bits & np.int64(0x7FFFFFFFFFFFFFFF)


@njit
def put(model, agenda, priority, time, serial, case, node):
    groups, entries = agenda
    key = (priority, time)
    entries[serial] = (case, node, 0)
    if key in groups:
        first, tail = groups[key]
        old_case, old_node, _ = entries[tail]
        entries[tail] = (old_case, old_node, serial)
        groups[key] = (first, serial)
        return
    groups[key] = (serial, serial)
    for i in range(len(model.lanes)):
        lane = model.lanes[i]
        if lane.level == priority:
            lane.group_count += 1
            if time < lane.earliest:
                time, lane.earliest = lane.earliest, time
            if time != math.inf:
                lane.times.put(time, priority=time_rank(time))
            return


@njit
def first_lane(model):
    for i in range(len(model.lanes)):
        if model.lanes[i].earliest != math.inf:
            return i
    return -1


@njit
def pop(model, agenda, index):
    groups, entries = agenda
    lane = model.lanes[index]
    time, priority = lane.earliest, lane.level
    key = (priority, time)
    serial, tail = groups[key]
    case, node, following = entries.pop(serial)
    if following:
        groups[key] = (following, tail)
    else:
        del groups[key]
        lane.group_count -= 1
        lane.earliest = lane.times.get() if lane.group_count else math.inf
    return priority, time, serial, case, node

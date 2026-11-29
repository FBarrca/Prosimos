"""Typed resource concurrency profiles for global and local multitasking."""

import cimba as cb


class Capacity(cb.Model):
    step: float = 0.0
    offsets: cb.Array[int]
    probabilities: cb.Array[float]

    @cb.function
    def can_overlap(self, when: float, tasks: int) -> bool:
        slot = 0 if self.step == 0 else int((when % 604800.0) // self.step)
        i = self.offsets[slot] + tasks
        return i < self.offsets[slot + 1] and cb.random.uniform() < self.probabilities[i]


def capacity(info, resource):
    cap = Capacity()
    rows = [[]]
    if info is not None and resource in info.res_multitask_info:
        profile = info.res_multitask_info[resource]
        if info.g_size:
            cap.step = float(info.g_size * 60)
            rows = [granule for day in profile for granule in day]
        else:
            rows = [profile]
    offsets, probs = [0], []
    for row in rows:
        probs.extend(row)
        offsets.append(len(probs))
    cap.offsets, cap.probabilities = cb.Array(offsets), cb.Array(probs)
    return cap

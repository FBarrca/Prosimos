"""Bounded duration and attribute distribution draws using the Cimba trial RNG."""

import math
from enum import IntEnum

import cimba as cb
from numba import njit


class Law(IntEnum):
    FIX = 0
    UNIFORM = 1
    NORM = 2
    EXPON = 3
    LOGNORM = 4
    GAMMA = 5
    TRIANG = 6
    HISTOGRAM = 7


@njit
def sample(law, mean, variance, std, low, high):
    if law == Law.FIX:
        return max(0.0, mean)
    if high == low:
        return max(0.0, low)
    for _ in range(100):
        if law == Law.UNIFORM:
            value = cb.random.uniform(low, high)
        elif law == Law.NORM:
            value = mean + std * cb.random.normal()
        elif law == Law.EXPON:
            scale = mean - low if mean >= low else mean
            value = low + scale * cb.random.exponential()
        elif law == Law.TRIANG:
            value = cb.random.triangular(low, mean, high)
        elif mean <= 0 or variance <= 0:
            value = mean
        elif law == Law.LOGNORM:
            sigma2 = math.log1p(variance / (mean * mean))
            value = math.exp(math.log(mean) - sigma2 / 2 + math.sqrt(sigma2) * cb.random.normal())
        else:
            value = cb.random.gamma(mean * mean / variance, variance / mean)
        if max(0.0, low) <= value <= high:
            return value
    if low <= mean <= high:
        return max(0.0, mean)
    return max(0.0, (low + high) / 2)

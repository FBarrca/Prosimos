"""Write the six standard event columns from native result arrays in bounded chunks."""

import csv
from datetime import timedelta
from io import StringIO

import numpy as np
from numba import njit

DAY_US = 86_400_000_000


def encoded_fields(values):
    # A second, empty column lets csv.writer apply the dialect's ordinary
    # in-row quoting rules even when the field itself is empty.
    parts = []
    for value in values:
        buf = StringIO(newline="")
        csv.writer(buf).writerow((value, ""))
        parts.append(buf.getvalue()[:-3].encode("utf-8"))
    offsets = np.cumsum([0, *map(len, parts)])
    return np.frombuffer(b"".join(parts), dtype=np.uint8), offsets


@njit(cache=True)
def write_clock(out, pos, t):
    for i in range(14, 8, -1):
        out[pos + i] = 48 + t % 10
        t //= 10
    out[pos + 8] = 46
    for i in (6, 3, 0):
        pair = t % 60
        t //= 60
        out[pos + i] = 48 + pair // 10
        out[pos + i + 1] = 48 + pair % 10
    out[pos + 2] = out[pos + 5] = 58


@njit(cache=True)
def append_field(out, pos, table, index):
    data, offsets = table
    size = offsets[index + 1] - offsets[index]
    out[pos : pos + size] = data[offsets[index] : offsets[index + 1]]
    return pos + size


@njit(cache=True)
def csv_chunk(rows, times, midnight, days, dates, zone, activities, resources):
    # Up to 19 case digits, five commas, three 32-byte timestamps, and CRLF.
    size = 122 * len(rows)
    for row in rows:
        for offsets, idx in ((activities[1], int(row[1])), (resources[1], int(row[2]))):
            if idx < 0:
                idx = len(offsets) - 2
            size += offsets[idx + 1] - offsets[idx]
    out = np.empty(size, dtype=np.uint8)
    pos = 0
    for i in range(len(rows)):
        case = int(rows[i, 0])
        end = pos + 1
        value = case
        while value >= 10:
            value //= 10
            end += 1
        for j in range(end - 1, pos - 1, -1):
            out[j] = 48 + case % 10
            case //= 10
        out[end] = 44
        pos = append_field(out, end + 1, activities, int(rows[i, 1]))
        for j in range(3):
            out[pos] = 44
            t = times[i, j] + midnight
            day = np.searchsorted(days, t // DAY_US)
            out[pos + 1 : pos + 11] = dates[day]
            out[pos + 11] = 32
            write_clock(out, pos + 12, t % DAY_US)
            out[pos + 27 : pos + 33] = zone
            pos += 33
        out[pos] = 44
        r = int(rows[i, 2])
        pos = append_field(out, pos + 1, resources, r if r >= 0 else len(resources[1]) - 2)
        out[pos : pos + 2] = (13, 10)
        pos += 2
    return out[:pos]


def write_standard(stream, rows, times, epoch, midnight, suffix, activities, resources):
    activities = encoded_fields(activities)
    resources = encoded_fields(resources)
    zone = np.frombuffer(suffix.encode("ascii"), dtype=np.uint8)
    for first in range(0, len(rows), 8192):
        block = slice(first, first + 8192)
        days = np.unique((times[block] + midnight) // DAY_US)
        dates = b"".join(
            (epoch + timedelta(days=int(day))).date().isoformat().encode("ascii") for day in days
        )
        prefixes = np.frombuffer(dates, dtype=np.uint8).reshape(-1, 10)
        data = csv_chunk(rows[block], times[block], midnight, days, prefixes, zone, activities, resources)
        stream.write(data.tobytes().decode("utf-8"))

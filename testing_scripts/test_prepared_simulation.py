from pathlib import Path
import csv
from datetime import timedelta
import numpy as np
import pytest
from pix_framework.statistics.distribution import DurationDistribution, DistributionType

from prosimos.native.api import PreparedSimulation
from prosimos.simulation_engine import run_simulation
from prosimos.native import results

ASSETS = Path(__file__).parent / 'assets'
MONDAY = '2024-01-01T00:00:00+00:00'


def prepared(**kwargs):
    return PreparedSimulation(ASSETS/'LoanApp_sequential_9-5.bpmn',
                              ASSETS/'LoanApp_arrival_fix_10.json', 32,
                              starting_at=MONDAY, **kwargs)


def test_modes_reuse_and_csv_parity(tmp_path, monkeypatch):
    scenario = prepared()
    events = scenario.run(seed=43)
    times = scenario.run(seed=43, mode='timestamps')
    np.testing.assert_array_equal(times.times, events.times)
    assert events.rows.shape[1] == 9 and len(events.rows) > 32
    assert times.rows is None and not times.times.flags.writeable
    assert scenario.experiment.snapshot._compiled is not None
    monkeypatch.setattr(results.random, 'getrandbits', lambda _:43)
    log = tmp_path/'events.csv'
    run_simulation(ASSETS/'LoanApp_sequential_9-5.bpmn', ASSETS/'LoanApp_arrival_fix_10.json',
                   32, log_out_path=log, starting_at=MONDAY)
    with log.open() as stream:
        rows = list(csv.DictReader(stream))
    from datetime import datetime
    expected = [[round((datetime.fromisoformat(row[k])-times.epoch).total_seconds()*1e6)
                 for k in ('enable_time','start_time','end_time')] for row in rows]
    np.testing.assert_array_equal(times.times, expected)
    old = events.times.copy()
    scenario.run(seed=1, total_cases=7)
    np.testing.assert_array_equal(events.times, old)
    summary = scenario.run(seed=43, mode='summary')
    assert summary.summary.summary_case_count == 32
    detailed = scenario.run(seed=43, mode='detailed')
    assert detailed.executed_events == len(events.rows)


def test_reconfigure_and_fresh_equivalence():
    scenario = prepared()
    original = scenario.run(seed=43)
    task = next(iter(scenario.setup.task_resource))
    resource = next(iter(scenario.setup.task_resource[task]))
    spec = DurationDistribution(DistributionType.FIXED, mean=123, var=0, std=0, minimum=123, maximum=123)
    experiment = scenario.experiment
    scenario.configure(task_durations={(task, resource): spec})
    assert scenario.experiment is experiment
    changed = scenario.run(seed=43)
    assert not np.array_equal(original.rows, changed.rows)
    # Reconstruct from the updated parsed setup: cached binding and fresh paths agree.
    import cimba as cb
    from prosimos.native.scenario import build
    model = build(scenario.setup, compact=True)
    model.compact = True
    native = cb.Experiment(model, seed=43).run(workers=1)
    np.testing.assert_array_equal(changed.rows, native[model].rows.trial(0, 0)[1].reshape(-1, 9))


def test_empty_and_invalid_modes():
    scenario = prepared()
    result = scenario.run(total_cases=0, mode='timestamps')
    assert result.times.shape == (0, 3)
    with pytest.raises(ValueError):
        scenario.run(mode='unknown')
    with pytest.raises(ValueError):
        scenario.run(total_cases=-1)


def test_calendar_resize_rebuilds_descriptors_and_preserves_old_results():
    from pix_framework.discovery.resource_calendar_and_performance.crisp.resource_calendar import RCalendar
    scenario = prepared()
    old = scenario.run(seed=43)
    old_times = old.times.copy()
    resource = scenario.resources[0]
    calendar = RCalendar('two_shifts')
    calendar.add_calendar_item('MONDAY', 'FRIDAY', '09:00:00', '12:00:00')
    calendar.add_calendar_item('MONDAY', 'FRIDAY', '13:00:00', '17:00:00')
    previous = scenario.experiment
    scenario.configure(resource_calendars={resource: calendar})
    assert scenario.experiment is not previous
    changed = scenario.run(seed=43)
    detailed = scenario.run(seed=43, mode='detailed')
    assert detailed.executed_events == len(changed.rows)
    np.testing.assert_array_equal(old.times, old_times)

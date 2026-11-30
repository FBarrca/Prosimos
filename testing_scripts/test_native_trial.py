import ast
import json
from pathlib import Path

import pytest
from pix_framework.statistics.distribution import DurationDistribution
from prosimos.batch_processing import OrFiringRule
from prosimos.control_flow_manager import BPMNGraph
from prosimos.event_attributes import EventAttribute
from prosimos.simulation_engine import run_simulation
from prosimos.simulation_setup import SimDiffSetup

ASSETS = Path(__file__).parent / "assets"
MONDAY = "2026-11-02T09:00:00+00:00"


@pytest.mark.parametrize(
    "overlap, expected",
    [
        (False, [0, 3600, 7200]),
        (True, [0, 0, 3600]),
    ],
)
def test_fixed_arrivals_execute_entire_trial_natively(tmp_path, monkeypatch, overlap, expected):
    settings = json.loads((ASSETS / "1_task-batch.json").read_text())
    settings["batch_processing"] = []
    settings["event_attributes"] = [
        {
            "event_id": "FIRST_ACTIVITY",
            "attributes": [
                {"name": "label", "type": "expression", "values": "'C' + 'imba'"},
            ],
        }
    ]
    if overlap:
        settings["multitask"] = {
            "type": "global",
            "values": [
                {
                    "resource_id": "BASE_RESOURCE",
                    "r_workload": 1,
                    "multitask_info": [
                        {"parallel_tasks": 1, "probability": 1.0},
                        {"parallel_tasks": 2, "probability": 0.0},
                    ],
                }
            ],
        }
    config = tmp_path / "scenario.json"
    config.write_text(json.dumps(settings))

    def python_transition(*args, **kwargs):
        pytest.fail("A trial called Python simulation code")

    for cls, name in [
        (BPMNGraph, "update_process_state"),
        (SimDiffSetup, "ideal_task_duration"),
        (DurationDistribution, "generate_sample"),
        (OrFiringRule, "is_true"),
        (EventAttribute, "get_next_value"),
    ]:
        monkeypatch.setattr(cls, name, python_transition)
    env = run_simulation(
        ASSETS / "1_task-batch.bpmn",
        config,
        3,
        starting_at=MONDAY,
        fixed_arrival_times=[0, 0, 0],
    )
    assert [t.event_list[0].started_at for t in env.log_info.trace_list] == expected
    assert [t.event_list[0].completed_at for t in env.log_info.trace_list] == [t + 3600 for t in expected]
    assert all(env.sim_setup.bpmn_graph.get_all_attributes(i)["label"] == "Cimba" for i in range(3))


def test_attribute_expression_catalog_in_compiled_trial(tmp_path):
    from testing_scripts.test_event_attributes import EXPRESSION_TEST_CONFIGS

    class Constants(ast.NodeTransformer):
        def __init__(self, variables):
            self.variables = variables

        def visit_Name(self, node):
            if node.id in self.variables:
                return ast.Constant(self.variables[node.id])
            return node

    settings = json.loads((ASSETS / "1_task-batch.json").read_text())
    settings["batch_processing"] = []
    attributes = []
    for i, config in enumerate(EXPRESSION_TEST_CONFIGS):
        expression = config["expression"]
        variables = config["event_attributes"]
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            pass
        else:
            expression = ast.unparse(Constants(variables).visit(tree))
        attributes.append({"name": f"expr{i}", "type": "expression", "values": expression})

    settings["event_attributes"] = [{"event_id": "FIRST_ACTIVITY", "attributes": attributes}]
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(settings))
    env = run_simulation(
        ASSETS / "1_task-batch.bpmn",
        path,
        1,
        starting_at=MONDAY,
        fixed_arrival_times=[0],
    )
    actual = env.sim_setup.bpmn_graph.get_all_attributes(0)
    for i, config in enumerate(EXPRESSION_TEST_CONFIGS):
        assert actual[f"expr{i}"] == config["expected_value"], config["test_name"]


def test_native_batching_and_inferred_calendar(tmp_path, monkeypatch):
    settings = json.loads((ASSETS / "1_task-batch.json").read_text())
    del settings["arrival_time_calendar"]
    config = tmp_path / "scenario.json"
    config.write_text(json.dumps(settings))

    def python_transition(*args, **kwargs):
        pytest.fail("Batch formation or routing ran in Python")

    monkeypatch.setattr(BPMNGraph, "update_process_state", python_transition)
    monkeypatch.setattr(OrFiringRule, "is_true", python_transition)
    output = tmp_path / "events.csv"
    env = run_simulation(
        ASSETS / "1_task-batch.bpmn",
        config,
        4,
        log_out_path=output,
        starting_at=MONDAY,
        fixed_arrival_times=[0] * 4,
    )
    events = [trace.event_list[0] for trace in env.log_info.trace_list]
    assert len({event.batch_id for event in events}) == 1
    assert all(event.started_at == 0 and event.completed_at == 7200 for event in events)
    assert len(output.read_text().splitlines()) == 5
    assert all(state.state_mask == 0 for state in env.all_process_states.values())


def test_file_reports_match_detailed_trial(tmp_path, monkeypatch):
    import csv

    from prosimos.native import results

    monkeypatch.setattr(results.random, "getrandbits", lambda bits: 37)
    config = json.loads((ASSETS / "LoanApp_arrival_fix_10.json").read_text())
    config["arrival_time_calendar"] = config["resource_calendars"][0]["time_periods"]
    scenario = tmp_path / "loan.json"
    scenario.write_text(json.dumps(config))
    for mode in ("compact", "detailed"):
        folder = tmp_path / mode
        folder.mkdir()
        if mode == "detailed":
            monkeypatch.setattr(results, "file_report", lambda env, fixed: False)
        monkeypatch.setattr(results.warning_logger, "warnings_queue", [])
        run_simulation(
            ASSETS / "LoanApp_sequential_9-5.bpmn",
            scenario,
            200,
            folder / "stats.csv",
            folder / "events.csv",
            starting_at=MONDAY,
        )
    compact, detailed = tmp_path / "compact", tmp_path / "detailed"
    assert (compact / "events.csv").read_bytes() == (detailed / "events.csv").read_bytes()
    assert sorted((compact / "simulation_warnings.txt").read_text().splitlines()) == sorted(
        (detailed / "simulation_warnings.txt").read_text().splitlines()
    )

    def cells(value):
        try:
            return float(value)
        except ValueError:
            return value

    with (
        (compact / "stats.csv").open() as first,
        (detailed / "stats.csv").open() as second,
    ):
        for a, b in zip(csv.reader(first), csv.reader(second), strict=True):
            for actual, expected in zip(map(cells, a), map(cells, b), strict=True):
                if isinstance(expected, float):
                    assert actual == pytest.approx(expected, abs=1e-9, rel=1e-12)
                else:
                    assert actual == expected


def test_standard_event_csv_matches_csv_writer():
    import csv
    from datetime import datetime, timedelta
    from io import StringIO

    import numpy as np
    from prosimos.native.event_csv import write_standard

    epoch = datetime.fromisoformat("2024-02-28T23:59:59.999998-03:30")
    activities = ['review, "café"', "next\r\nline", ""]
    resources = ["作業者", "No assigned resource"]
    rows = np.array([[9, 0, 0], [10, 1, -1], [10000, 2, 0]], dtype=float)
    times = np.array([[-3, 1, 2], [3, 4, 5], [6, 86_400_000_001, 86_400_000_002]], dtype=np.int64)
    actual, expected = StringIO(newline=""), StringIO(newline="")
    write_standard(actual, rows, times, epoch, 86_399_999_998, "-03:30", activities, resources)
    writer = csv.writer(expected)
    for (case, activity, resource), offsets in zip(rows.astype(int), times):
        dates = [
            (epoch + timedelta(microseconds=int(t))).isoformat(sep=" ", timespec="microseconds")
            for t in offsets
        ]
        writer.writerow((case, activities[activity], *dates, resources[resource]))
    assert actual.getvalue() == expected.getvalue()


@pytest.mark.parametrize(
    "bpmn, scenario, fixed, compact, specialized",
    [
        ("LoanApp_sequential_9-5", "LoanApp_arrival_fix_10", None, True, True),
        ("LoanApp_sequential_9-5", "LoanApp_arrival_fix_10", None, False, False),
        ("LoanApp_sequential_9-5", "LoanApp_arrival_fix_10", [0], True, False),
        ("1_task-batch", "1_task-batch", None, True, False),
        ("gateway_conditions/gateway_condition_xor_model", "gateway_conditions/gateway_all_true_condition", None, True, False),
    ],
)
def test_control_flow_specialization(bpmn, scenario, fixed, compact, specialized):
    from prosimos.native.model import ControlFlowSimulation
    from prosimos.native.scenario import build

    setup = SimDiffSetup(ASSETS / (bpmn + ".bpmn"), ASSETS / (scenario + ".json"), False, 1)
    assert isinstance(build(setup, fixed, compact=compact), ControlFlowSimulation) == specialized


@pytest.mark.parametrize(
    "model, parameters",
    [
        ("and_example/AND_join", "and_example/AND_join"),
        ("timer_with_task", "timer_with_task"),
        ("gateway_conditions/gateway_condition_or_model", "gateway_conditions/gateway_no_condition"),
    ],
)
def test_control_flow_log_matches_full_trial(tmp_path, monkeypatch, model, parameters):
    from prosimos.native import results

    monkeypatch.setattr(results.random, "getrandbits", lambda bits: 43)
    logs = []
    for compact in (True, False):
        monkeypatch.setattr(results, "file_report", lambda env, fixed: compact)
        path = tmp_path / f"events-{compact}.csv"
        run_simulation(
            ASSETS / (model + ".bpmn"),
            ASSETS / (parameters + ".json"),
            32,
            log_out_path=path,
            starting_at=MONDAY,
            is_event_added_to_log=True,
        )
        logs.append(path.read_bytes())
    assert logs[0] == logs[1]


def test_compact_log_observer_matches_exported_timestamps(tmp_path):
    import csv
    from datetime import datetime, timedelta

    observed = []

    def observe(epoch, offsets):
        observed.extend(tuple(epoch + timedelta(microseconds=int(value)) for value in row) for row in offsets)

    path = tmp_path / "events.csv"
    run_simulation(
        ASSETS / "timer_with_task.bpmn", ASSETS / "timer_with_task.json", 8,
        log_out_path=path, starting_at=MONDAY, log_time_observer=observe,
    )
    with path.open() as stream:
        written = [
            tuple(datetime.fromisoformat(row[key]) for key in ("start_time", "end_time"))
            for row in csv.DictReader(stream)
        ]
    assert written and written == observed


def test_markov_empty_initial_state_populates_an_unset_attribute(tmp_path):
    import csv

    settings = json.loads((ASSETS / "1_task-batch.json").read_text())
    settings["batch_processing"] = []
    transitions = {"": {"ready": 1.0}, "ready": {"done": 1.0}}
    attr = EventAttribute("FIRST_ACTIVITY", "stage", "discrete", transitions)
    assert attr.get_next_value({}) == "ready"
    assert attr.get_next_value({"stage": "ready"}) == "done"
    assert attr.get_next_value({"stage": "other"}) == "other"
    settings["event_attributes"] = [
        {"event_id": "FIRST_ACTIVITY", "attributes": [{"name": "stage", "type": "discrete", "values": transitions}]}
    ]
    profile = tmp_path / "params.json"
    profile.write_text(json.dumps(settings))
    path = tmp_path / "log.csv"
    run_simulation(ASSETS / "1_task-batch.bpmn", profile, 5, log_out_path=path, starting_at=MONDAY)
    with path.open() as stream:
        assert [row["stage"] for row in csv.DictReader(stream)] == ["ready"] * 5

import csv
import datetime
import os
from datetime import timedelta

import pytz

from prosimos.execution_info import TaskEvent
from prosimos.native.results import run as run_native_trial
from prosimos.file_manager import FileManager
from prosimos.simulation_properties_parser import parse_datetime
from prosimos.simulation_setup import SimDiffSetup
from prosimos.simulation_stats_calculator import LogInfo
from prosimos.warning_logger import warning_logger


class SimResource:
    def __init__(self):
        self.switching_time = 0
        self.allocated_tasks = 0
        self.worked_time = 0
        self.available_time = 0
        self.last_released = 0


class SimBPMEnv:
    def __init__(self, sim_setup: SimDiffSetup, stat_fwriter, log_fwriter):
        self.sim_setup = sim_setup
        self.stat_fwriter = stat_fwriter
        self.log_stream = None
        self.log_time_observer = None
        self.additional_columns = self.sim_setup.all_attributes.get_all_columns_generated()
        if self.sim_setup.batch_processing not in [None, {}]:
            self.additional_columns.append("batch_id")
        self.log_writer = FileManager(10000, log_fwriter, self.additional_columns)
        self.log_info = LogInfo(sim_setup)
        self.executed_events = 0
        self.time_update_process_state = 0

        self.sim_resources = {r: SimResource() for r in sim_setup.resources_map}

    def get_csv_row_data(self, full_event: TaskEvent):
        """
        Return array of values for one line of the csv file based on full_event information.
        In case we have defined case attributes setup, we will have additional columns besides the basic ones.
        """

        resource_name = (
            self.sim_setup.resources_map[full_event.resource_id].resource_name
            if full_event.resource_id is not None
            else "No assigned resource"
        )

        row_basic_info = verify_miliseconds(
            [
                full_event.p_case,
                self.sim_setup.bpmn_graph.element_info[full_event.task_id].name,
                full_event.enabled_datetime,
                full_event.started_datetime,
                full_event.completed_datetime,
                resource_name,
            ]
        )

        all_attrs = self.sim_setup.bpmn_graph.get_all_attributes(full_event.p_case)

        # values = ["" if all_attrs.get(col) is None else all_attrs.get(col) for col in self.additional_columns]
        values = ["" if all_attrs.get(col) is None else all_attrs.get(col) for col in self.additional_columns if col != "batch_id"]
        if self.log_writer.has_batch:
            values.append(str(full_event.batch_id))
        return [*row_basic_info, *values]

    def simulation_datetime_from(self, simpy_time):
        return self.sim_setup.start_datetime + timedelta(seconds=simpy_time)

    def simulation_at_from_datetime(self, datetime):
        td = datetime - self.sim_setup.start_datetime
        return td.seconds

    def get_utilization_for(self, resource_id):
        if self.sim_resources[resource_id].available_time == 0:
            return -1
        return self.sim_resources[resource_id].worked_time / self.sim_resources[resource_id].available_time


def execute_full_process(bpm_env: SimBPMEnv, fixed_starting_times=None):
    run_native_trial(bpm_env, fixed_starting_times)


def run_simulation(
    bpmn_path,
    json_path,
    total_cases,
    stat_out_path=None,
    log_out_path=None,
    starting_at=None,
    is_event_added_to_log=False,
    fixed_arrival_times=None,
    *,
    log_time_observer=None,
):
    """Optionally observe compact log timestamps as (epoch, start/end microsecond offsets)."""
    diffsim_info = SimDiffSetup(bpmn_path, json_path, is_event_added_to_log, total_cases)

    if not diffsim_info:
        return None

    starting_at_datetime = (
        parse_datetime(starting_at, True) if starting_at else pytz.utc.localize(datetime.datetime.now())
    )
    diffsim_info.start_datetime = starting_at_datetime

    if stat_out_path is None and log_out_path is None:
        return run_cimba_simulation(diffsim_info, None, None, fixed_arrival_times)

    csv_writer_config = {
        'delimiter': ',',
        'quotechar': '"',
        'quoting': csv.QUOTE_MINIMAL
    }

    stat_csv_file = open(stat_out_path, mode="w", newline="", encoding="utf-8") if stat_out_path else None
    log_csv_file = open(log_out_path, mode="w", newline="", encoding="utf-8") if log_out_path else None

    try:
        stat_writer = csv.writer(stat_csv_file, **csv_writer_config) if stat_csv_file else None
        log_writer = csv.writer(log_csv_file, **csv_writer_config) if log_csv_file else None

        result = run_cimba_simulation(
            diffsim_info, stat_writer, log_writer, fixed_arrival_times,
            log_stream=log_csv_file, log_time_observer=log_time_observer,
        )
    finally:
        if stat_csv_file:
            stat_csv_file.close()
        if log_csv_file:
            log_csv_file.close()

    warning_file_name = "simulation_warnings.txt"
    if stat_out_path:
        warning_file_path = os.path.join(os.path.dirname(stat_out_path), warning_file_name)
    elif log_out_path:
        warning_file_path = os.path.join(os.path.dirname(log_out_path), warning_file_name)
    else:
        warning_file_path = warning_file_name

    with open(warning_file_path, "w") as warning_file:
        for warning in warning_logger.get_all_warnings():
            warning_file.write(f"{warning}\n")

    return result


def run_cimba_simulation(diffsim_info, stat_fwriter, log_fwriter, fixed_starting_times=None, *, log_stream=None, log_time_observer=None):
    bpm_env = SimBPMEnv(diffsim_info, stat_fwriter, log_fwriter)
    bpm_env.log_stream = log_stream
    bpm_env.log_time_observer = log_time_observer
    execute_full_process(bpm_env, fixed_starting_times)
    if fixed_starting_times is None and log_fwriter is None and stat_fwriter is None:
        return bpm_env.log_info.compute_process_kpi(bpm_env), bpm_env.log_info
    if log_fwriter:
        bpm_env.log_writer.force_write()
    if stat_fwriter:
        bpm_env.log_info.save_joint_statistics(bpm_env)

    if fixed_starting_times is not None:
        return bpm_env

    warning_logger.add_warnings(bpm_env.sim_setup.bpmn_graph.simulation_execution_stats.find_issues())

    return None


# Compatibility for callers of the previous runner name.
run_simpy_simulation = run_cimba_simulation


def verify_miliseconds(array):
    """
    In case of datetime.microsecond = 0, standard converter does not print microseconds
    So we force the conversion, so that the datetime format is the same for every datetime in the final file
    Indexes correspond to the next values:
        2 - enabled_datetime
        3 - start_datetime
        4 - end_datetime
    """
    for i in range(2, 5):
        if array[i].microsecond == 0:
            array[i] = _get_string_from_datetime(array[i])

    return array


def _get_string_from_datetime(datetime):
    datetime_without_colon = datetime.strftime("%Y-%m-%d %H:%M:%S.%f%z")
    return "{0}:{1}".format(datetime_without_colon[:-2], datetime_without_colon[-2:])

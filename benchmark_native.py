"""Benchmark cold/warm simulation phases; run from a checkout with Cimba installed.

python benchmark_native.py --cases 1000 10000 --repeats 5 --output benchmark.json
Use --legacy-only against the previous revision for an end-to-end CSV baseline.
"""
import argparse
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=int, nargs='+', default=[1000, 10000])
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-only', action='store_true')
    args = parser.parse_args()
    from prosimos.simulation_engine import run_simulation
    from prosimos.native import results
    results.random.getrandbits = lambda _: 43
    assets = Path(__file__).parent/'testing_scripts/assets'
    bpmn = assets/'LoanApp_sequential_9-5.bpmn'
    settings = assets/'LoanApp_arrival_fix_10.json'
    epoch = '2024-01-01T00:00:00+00:00'
    measurements = []
    with tempfile.TemporaryDirectory() as directory:
        for n in args.cases:
            for repeat in range(args.repeats + 1):
                start = perf_counter()
                run_simulation(bpmn, settings, n, log_out_path=Path(directory)/'events.csv', starting_at=epoch)
                measurements.append(dict(mode='legacy_csv', cases=n, repeat=repeat, total=perf_counter()-start))
        if not args.legacy_only:
            from prosimos.native.api import PreparedSimulation
            start = perf_counter()
            prepared = PreparedSimulation(bpmn, settings, args.cases[0], starting_at=epoch)
            preparation = perf_counter()-start
            for n in args.cases:
                for mode in ('events', 'timestamps', 'summary'):
                    for repeat in range(args.repeats + 1):
                        result = prepared.run(total_cases=n, mode=mode, seed=43)
                        measurements.append(dict(mode=mode, cases=n, repeat=repeat,
                                preparation=preparation, **result.timings))
    output = dict(python=platform.python_version(), platform=platform.platform(),
                  fixture=str(bpmn.name), seed=43, measurements=measurements)
    text = json.dumps(output, indent=2)
    if args.output:
        args.output.write_text(text+'\n')
    else:
        print(text)


if __name__ == '__main__':
    main()

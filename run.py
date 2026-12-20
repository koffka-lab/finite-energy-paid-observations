"""Recompute the study and compare the results with the bundled reference files."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from src import experiment7, experiment8, experiments1_6, three_task

ARCHIVE = Path(__file__).resolve().parent / 'archived'
TIMINGS = {'cpu_s', 'wall_s', 'cpu_s_median', 'wall_s_median', 'cpu_s_min', 'cpu_s_max'}
EXPECTED = {f'ex{i}.csv' for i in range(1, 7)} | {
    'experiment7/results.csv', 'experiment7/certificates.json',
    'experiment8/theory.csv', 'experiment8/runs.csv', 'experiment8/summary.csv',
    'three_task/certificates.csv', 'three_task/frontiers.csv',
}


def equal_value(a, b):
    if a == b:
        return True
    try:
        left, right = float(a), float(b)
    except (ValueError, TypeError):
        return False
    # Keep very small work and entropy values on their own numerical scales.
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=0.0)


def compare(reference, result, name):
    if reference.suffix == '.json':
        assert json.loads(reference.read_text('utf-8')) == json.loads(result.read_text('utf-8')), name
        return
    with reference.open(encoding='utf-8', newline='') as a, result.open(encoding='utf-8', newline='') as b:
        orig, new = list(csv.reader(a)), list(csv.reader(b))
    assert orig[0] == new[0] and len(orig) == len(new), f'{name} header or row count'
    for line, (row_a, row_b) in enumerate(zip(orig[1:], new[1:]), 2):
        assert len(row_a) == len(row_b) == len(orig[0]), f'{name} row {line} width'
        for header, old, current in zip(orig[0], row_a, row_b):
            label = f'{name} line {line}, {header}'
            if header in TIMINGS:
                assert all(math.isfinite(float(x)) and float(x) > 0 for x in (old, current)), label
            elif header == 'max_kernel_error':
                # Residuals close to zero can vary by a few ulps across math libraries.
                assert all(0 <= float(x) <= 1e-14 for x in (old, current)), label
            else:
                assert equal_value(old, current), f'{label}: {old} vs {current}'


def verify_timing_summary(folder):
    """Recompute the four timing summaries from their own five raw trials."""
    def rows(stem):
        with (folder/'experiment8'/f'{stem}.csv').open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))

    raw = rows('runs')
    summary = rows('summary')
    expected = {(g, method) for g in (0.5, 1/32) for method in ('alternating', 'visible')}
    assert len(raw) == 20 and len(summary) == 4, 'Wrong timing table size'
    for row in summary:
        key = float(row['gamma']), row['method']
        assert key in expected, f'Unrecognised or repeated timing group {key}'
        expected.remove(key)
        trials = [r for r in raw if (float(r['gamma']), r['method']) == key]
        assert sorted(int(r['replicate']) for r in trials) == list(range(5)), key
        cpu = [float(r['cpu_s']) for r in trials]
        wall = [float(r['wall_s']) for r in trials]
        for col, value in [('cpu_s_median', statistics.median(cpu)),
                           ('wall_s_median', statistics.median(wall)),
                           ('cpu_s_min', min(cpu)), ('cpu_s_max', max(cpu))]:
            assert float(row[col]) == value, f'Inconsistent timing summary {key} {col}'


def check(folder, figures):
    print('Checking the three-task frontiers and 288 absorbing walks...', flush=True)
    curves = three_task.run(folder)
    print('Running experiments 1–6...', flush=True)
    experiments1_6.run(folder)
    print('Solving experiment 7 by rational arithmetic and a full tree...', flush=True)
    experiment7.run(folder)
    print('Running experiment 8 with 20 timed trials...', flush=True)
    experiment8.run(folder)
    for name in sorted(EXPECTED):
        compare(ARCHIVE/name, folder/name, name)
    for source in (ARCHIVE, folder):
        verify_timing_summary(source)
    print('PASS. All 12 CSV tables and the rational certificates agree. Timings vary.')
    if figures:
        from src.figures import draw
        draw(folder, curves)
        print('Generated five plots.')


def main():
    if not __debug__:
        raise SystemExit('Run without Python optimization so all checks are enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Save fresh calculations in a new directory.')
    parser.add_argument('--figures', action='store_true', help='Also render all plots. Requires --output.')
    args = parser.parse_args()
    if args.output:
        target = args.output.resolve()
        if target.is_relative_to(ARCHIVE.resolve()) or target.exists():
            parser.error('Choose a new directory outside archived/.')
        target.mkdir(parents=True, exist_ok=False)
        check(target, args.figures)
        print(f'Saved new results to {target}')
    elif args.figures:
        parser.error('Use --figures with --output.')
    else:
        with TemporaryDirectory() as tmp:
            check(Path(tmp), False)


if __name__ == '__main__':
    main()

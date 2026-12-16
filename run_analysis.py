"""Reproduce and verify the managerial job design study results using the bundled data."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

PACKAGE = Path(__file__).resolve().parent
DATA = PACKAGE / 'data'
REFERENCE = PACKAGE / 'reference_results'


def verify_inputs():
    with (DATA / 'inventory.csv').open(encoding='utf-8', newline='') as inventory:
        for entry in csv.DictReader(inventory):
            path = DATA / entry['file']
            with path.open('rb') as source:
                digest = hashlib.file_digest(source, 'sha256').hexdigest()
            if digest != entry['sha256']:
                raise ValueError(f'Input checksum differs: {path.name}')


def verify_results(results):
    for expected in sorted(REFERENCE.glob('*.csv')):
        actual = pd.read_csv(results / expected.name)
        try:
            assert_frame_equal(
                actual, pd.read_csv(expected), check_dtype=False,
                check_exact=False, rtol=1e-7, atol=1e-10,
            )
        except AssertionError as error:
            raise RuntimeError(f'Results differ in {expected.name}') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PACKAGE / 'reproduced_results',
                        help='Output directory for the reproduced CSV files')
    args = parser.parse_args()
    if args.output.resolve() in (DATA, REFERENCE):
        parser.error('Choose a separate output directory from data and reference_results')
    verify_inputs()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
    for script, paths in [
        ('estimate.py', (DATA, args.output)),
        ('configurations.py', (DATA, args.output)),
        ('expense_paths.py', (DATA, args.output)),
        ('job_design.py', (DATA, args.output)),
        ('classifier_metrics.py', (DATA, args.output)),
        ('model_check.py', ()),
    ]:
        subprocess.run(
            [sys.executable, PACKAGE / 'code' / script, *paths], check=True, env=env
        )
    verify_results(args.output)
    print(f'All reproduced result files match the bundled reference results: {args.output}')


if __name__ == '__main__':
    main()

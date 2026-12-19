#!/usr/bin/env python3
"""Run the checks and print the results to standard output."""

import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = ('appell', 'mixed', 'cycles', 'fourth', 'linear_checks',
           'matrix_checks', 'quantitative', 'euler', 'projective', 'gap',
           'fourier', 'flow')


if __name__ == '__main__':
    env = os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        env[name] = '1'
    env.pop('PYTHONOPTIMIZE', None)
    for script in SCRIPTS:
        print(f'--- {script}.py ---', flush=True)
        subprocess.run([sys.executable, '-B', script + '.py'], cwd=HERE,
                       env=env, check=True)
    print(f'All {len(SCRIPTS)} checks passed.')

"""Reproduces Table 2 of the paper: median run time of each method in the
experiment of Figure 4, for the first 10 covariances and M in {10, 50, 100},
with 8 runs executed in parallel.

Usage:
    python experiments/table2.py           # table from results/table2.json
    python experiments/table2.py --rerun   # rerun the 210 tasks (about 5 minutes on 8 cores)

Outputs: results/table2.json. Prints the rows of Table 2 in LaTeX, with three
significant digits.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

from figure4 import METHODS, key, sweep

M_LIST = [10, 50, 100]
N_TRIALS = 10
JOBS = 8
RES_JSON = os.path.join(ROOT, 'results', 'table2.json')
ROWS = [('gd2', 'GD, $K=2P$'), ('gd1', 'GD, $K=P$'), ('newton', 'Newton'), ('atom1', 'ATOM1'),
        ('atom2', 'ATOM2'), ('em', 'EM'), ('ref', 'Reference MLE')]


if __name__ == '__main__':
    out = sweep(RES_JSON, METHODS, M_LIST, N_TRIALS, JOBS, rerun='--rerun' in sys.argv[1:])
    print(' & ' + ' & '.join(f'$M={M}$' for M in M_LIST) + r'\\')
    for m, label in ROWS:
        med = [np.median([out[key(m, M, s)]['time'] for s in range(N_TRIALS)]) for M in M_LIST]
        print(label + ' & ' + ' & '.join(f'${t:.3g}$' for t in med) + r'\\')

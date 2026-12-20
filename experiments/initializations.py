"""Reproduces the check at the end of Section 5.3 of the paper: Algorithm 1
from its standard initialization and from 50 random initializations.

P = 15, K = 2P and M in {5, 8, 11, 15, 30, 60, 150, 600, 3000}, with 20 random
true covariances for each M (src/data.py, seed SeedSequence([P, M, trial, 7])).
A random initialization draws the frequencies uniformly in [0, 2 pi) and the
amplitudes uniformly in [0.05, 1.95] tr(S) / (P K). The step sizes, the
backtracking parameters and the stopping rule are those of Figure 3, with a
cap of 20,000 iterations.

The paper reports M >= 8. For M = 5 < P/2 the MLE may not exist, and these
runs are printed separately.

Usage:
    python experiments/initializations.py           # numbers from results/initializations.json
    python experiments/initializations.py --rerun   # rerun the 180 data sets, 51 runs each

Outputs: results/initializations.json
"""
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.caratheodory import armijo_step, build_cov, gradients, initialize, inv_softplus, nll
from src.data import random_covariance, sample_snapshots, scm
from src.reference_mle import crb_first_row

warnings.filterwarnings('ignore')

P = 15
K = 2 * P
M_LIST = [5, 8, 11, 15, 30, 60, 150, 600, 3000]
N_TRIALS = 20
N_RAND = 50
CAP = 20000
ALPHA, BETA, LR_A0, LR_F0 = 0.3, 0.5, 0.3, 6e-3
TOL_REL, PATIENCE, MAX_TRIALS = 1e-12, 50, 30
TOL_NLL = 1e-6                     # two runs reached the same NLL
RES_JSON = os.path.join(ROOT, 'results', 'initializations.json')


def random_init(S, rng):
    freqs = rng.uniform(0, 2 * np.pi, K)
    amps = np.trace(S).real / (P * K) * rng.uniform(0.05, 1.95, K)
    return freqs, inv_softplus(amps)


def gd(S, freqs, weights):
    stable, loss_prev, reason, it = 0, None, 'cap', 0
    for it in range(CAP):
        C, V, s = build_cov(freqs, weights, P)
        loss = nll(C, S)
        gw, gf = gradients(C, S, V, s, weights, P)
        if loss_prev is not None and (loss_prev - loss) <= TOL_REL * abs(loss):
            stable += 1
        else:
            stable = 0
        if stable >= PATIENCE:
            reason = 'small_decrease'
            break
        loss_prev = loss
        cf, cw, ok = armijo_step(freqs, weights, S, gf, gw, loss, P, LR_F0, LR_A0,
                                 ALPHA, BETA, MAX_TRIALS)
        if not ok:
            reason = 'ls_fail'
            break
        freqs, weights = np.mod(cf, 2 * np.pi), cw
    C = build_cov(freqs, weights, P)[0]
    return C, nll(C, S), it, reason


def make_data(M, seed):
    rng = np.random.default_rng(np.random.SeedSequence([P, M, seed, 7]))
    C = random_covariance(P, rng)
    S = scm(sample_snapshots(C, M, rng))
    return C, 0.5 * (S + S.conj().T), rng


def run_job(job):
    M, seed = job
    C, S, rng = make_data(M, seed)
    crb = crb_first_row(C, M)
    inits = [initialize(S, K)] + [random_init(S, rng) for _ in range(N_RAND)]
    runs, mats = [], []
    t0 = time.time()
    for f0, w0 in inits:
        Ch, L, it, reason = gd(S, f0.copy(), w0.copy())
        ev = np.linalg.eigvalsh(Ch)
        runs.append(dict(loss=float(L), iters=int(it), reason=reason,
                         rel_err=float(np.linalg.norm(Ch - C) / np.linalg.norm(C)),
                         mse_crb=float(np.mean(np.abs(Ch[0, :] - C[0, :]) ** 2) / crb),
                         lam_min_rel=float(ev[0] / ev.mean())))
        mats.append(Ch)
    best = int(np.argmin([r['loss'] for r in runs]))
    for r, Ch in zip(runs, mats):
        r['dist_to_best'] = float(np.linalg.norm(Ch - mats[best]) / np.linalg.norm(mats[best]))
    ev_S = np.linalg.eigvalsh(S)
    Li = np.linalg.inv(np.linalg.cholesky(C))
    return f'P={P}|M={M}|seed={seed}', dict(
        P=P, M=M, seed=seed, K=K, best=best, S_pd=bool(ev_S[0] > 1e-10 * ev_S[-1]),
        d=float(np.linalg.norm(Li @ (S - C) @ Li.conj().T)),      # d of Theorem 2
        time=time.time() - t0, runs=runs)


def sweep(rerun=False):
    os.makedirs(os.path.dirname(RES_JSON), exist_ok=True)
    out = {} if rerun or not os.path.exists(RES_JSON) else json.load(open(RES_JSON))
    jobs = [(M, s) for M in M_LIST for s in range(N_TRIALS) if f'P={P}|M={M}|seed={s}' not in out]
    if not jobs:
        print(f'Loaded {RES_JSON} (use --rerun to recompute)')
        return out
    print(f'{len(jobs)} data sets to run', flush=True)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for n, (key, r) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            out[key] = r
            print(f'[{n}/{len(jobs)}] {key} {r["time"]:.0f}s', flush=True)
            if n % 10 == 0 or n == len(jobs):
                json.dump(out, open(RES_JSON, 'w'))
    json.dump(out, open(RES_JSON, 'w'))
    return out


def report(sets, title):
    runs = [(v, r) for v in sets for r in v['runs']]
    best = lambda v: v['runs'][v['best']]['loss']
    met = [(v, r) for v, r in runs if r['reason'] == 'small_decrease']
    cap = [(v, r) for v, r in runs if r['reason'] == 'cap']
    ls = [(v, r) for v, r in runs if r['reason'] == 'ls_fail']
    at = lambda lst: sum(r['loss'] - best(v) <= TOL_NLL for v, r in lst)
    print(title)
    print(f'  {len(sets)} data sets, {len(runs)} runs, d from {min(v["d"] for v in sets):.2f} '
          f'to {max(v["d"] for v in sets):.2f}')
    print(f'  standard initialization reached the lowest NLL (to within {TOL_NLL:g}) on '
          f'{sum(v["runs"][0]["loss"] - best(v) <= TOL_NLL for v in sets)} data sets')
    print(f'  met the stopping rule: {len(met)} runs, {at(met)} of them at the lowest NLL')
    print(f'  stopped by the iteration cap: {len(cap)} runs, {at(cap)} of them at the lowest NLL')
    print(f'  line search failed: {len(ls)} runs')
    print('  M with a singular S:', sorted({v['M'] for v in sets if not v['S_pd']}))


if __name__ == '__main__':
    data = sweep(rerun='--rerun' in sys.argv[1:])
    report([v for v in data.values() if v['M'] >= 8], 'M >= 8 (Section 5.3)')
    report([v for v in data.values() if v['M'] == 5], '\nM = 5 < P/2 (not in the paper)')

"""Reproduces Table 3 and the condition numbers of Appendix E of the paper:
sensitivity of the speedup from overparameterization to the step sizes and
the backtracking parameters, in the population setting (S = C).

The ensemble and the run rules are those of Figure 2 (src/data.py with
default_rng(seed), seeds 1 to 20): initialization of Algorithm 1, at most 25
trial steps per iteration, and a cap of 30,000 iterations. A run succeeds once
||C-hat - C||_F / ||C||_F <= 1e-2. K is P, 2P or 4P.

  P = 15         one parameter changed at a time from the base values
                 (eta_a, eta_w, alpha, beta) = (0.3, 6e-3, 0.3, 0.5)
  P = 10 and 30  eta_w in {2e-3, 6e-3, 2e-2}, the other values at the base

The base runs continue to a relative error of 1e-3. There we compute the
condition number of H^{1/2} J Lambda J^T H^{1/2}, where J is the Jacobian of
the 2P-1 real lag coordinates with respect to the parameters, Lambda =
diag(eta_a I, eta_w I), and H is the Hessian of the NLL in the lag
coordinates at C.

Usage:
    python experiments/table3.py           # table from results/table3.json
    python experiments/table3.py --rerun   # rerun the 900 runs

Outputs: results/table3.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.caratheodory import armijo_step, build_cov, gradients, initialize, nll, sigmoid, softplus
from src.data import random_covariance
from src.reference_mle import fisher_information

BASE = dict(eta_a=0.3, eta_w=6e-3, alpha=0.3, beta=0.5)
CAP, MAX_TRIALS, THR, THR_FINE = 30000, 25, 1e-2, 1e-3
SEEDS = range(1, 21)
KFAC = [1, 2, 4]
RES_JSON = os.path.join(ROOT, 'results', 'table3.json')


def configs():
    out = [('base', 15, dict(BASE))]
    for name, vals in [('eta_a', [0.1, 1.0]), ('eta_w', [2e-3, 2e-2]),
                       ('alpha', [0.1, 0.45]), ('beta', [0.3, 0.8])]:
        for v in vals:
            out.append((f'{name}={v:g}', 15, dict(BASE, **{name: v})))
    for P in [10, 30]:
        for v in [2e-3, 6e-3, 2e-2]:
            out.append(('base' if v == 6e-3 else f'eta_w={v:g}', P, dict(BASE, eta_w=v)))
    return out


def local_condition(freqs, weights, C, cfg):
    P = C.shape[0]
    ell = np.arange(P)[:, None]
    E = np.exp(1j * ell * freqs[None, :])                  # c_l = sum_k s_k e^{i l w_k}
    da = sigmoid(weights)[None, :] * E
    dw = softplus(weights)[None, :] * 1j * ell * E

    def realify(D):
        return np.vstack([D[0:1].real, D[1:].real, D[1:].imag])

    J = np.hstack([realify(da), realify(dw)])               # (2P-1) x 2K
    lam = np.concatenate([np.full(len(freqs), cfg['eta_a']), np.full(len(freqs), cfg['eta_w'])])
    G = (J * lam[None, :]) @ J.T                            # J Lambda J^T
    H = fisher_information(C)
    w, U = np.linalg.eigh(H)
    Hh = (U * np.sqrt(w)) @ U.T
    ev = np.linalg.eigvalsh(Hh @ G @ Hh)
    evG = np.linalg.eigvalsh(G)
    return dict(kappa=float(ev[-1] / ev[0]), lam_min=float(ev[0]), lam_max=float(ev[-1]),
                kappa_G=float(evG[-1] / evG[0]),
                amp_min_rel=float(softplus(weights).min() / softplus(weights).mean()))


def run(job):
    name, P, cfg, kf, seed = job
    C = random_covariance(P, np.random.default_rng(seed))
    K = kf * P
    freqs, weights = initialize(C, K)
    fine = name == 'base'
    nC = np.linalg.norm(C)
    it_thr, it_fine, reason = None, None, 'cap'
    t0 = time.time()
    for it in range(CAP + 1):
        Cm, V, s = build_cov(freqs, weights, P)
        err = float(np.linalg.norm(Cm - C) / nC)
        if it_thr is None and err <= THR:
            it_thr = it
            if not fine:
                reason = 'thr'
                break
        if fine and err <= THR_FINE:
            it_fine, reason = it, 'fine'
            break
        if it == CAP:
            break
        loss = nll(Cm, C)
        gw, gf = gradients(Cm, C, V, s, weights, P)
        freqs, weights, ok = armijo_step(freqs, weights, C, gf, gw, loss, P, cfg['eta_w'],
                                         cfg['eta_a'], cfg['alpha'], cfg['beta'], MAX_TRIALS)
        if not ok:
            reason = 'ls_fail'
            break
        freqs = np.mod(freqs, 2 * np.pi)
    out = dict(name=name, P=P, K=K, kf=kf, seed=seed, cfg=cfg, it_thr=it_thr, it_fine=it_fine,
               reason=reason, err=err, time=time.time() - t0)
    if fine:
        out.update(local_condition(freqs, weights, C, cfg))
    return f'{name}|P={P}|kf={kf}|seed={seed}', out


def sweep(rerun=False):
    os.makedirs(os.path.dirname(RES_JSON), exist_ok=True)
    out = {} if rerun or not os.path.exists(RES_JSON) else json.load(open(RES_JSON))
    jobs = [(n, P, c, kf, s) for n, P, c in configs() for kf in KFAC for s in SEEDS
            if f'{n}|P={P}|kf={kf}|seed={s}' not in out]
    if not jobs:
        print(f'Loaded {RES_JSON} (use --rerun to recompute)')
        return out
    jobs.sort(key=lambda j: (-j[1], j[3]))    # large P and small K first: these are the slowest
    print(f'{len(jobs)} runs', flush=True)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for n, (key, r) in enumerate(pool.imap_unordered(run, jobs), 1):
            out[key] = r
            if n % 20 == 0 or n == len(jobs):
                json.dump(out, open(RES_JSON, 'w'))
                print(f'[{n}/{len(jobs)}] {key} it={r["it_thr"]} t={r["time"]:.0f}s', flush=True)
    json.dump(out, open(RES_JSON, 'w'))
    return out


def summary(d):
    print(f"{'setting':>12} {'P':>3} | " + ' | '.join(f'K={kf}P: median (success)' for kf in KFAC)
          + ' | speedup P->2P, P->4P')
    for n, P, c in configs():
        row = []
        for kf in KFAC:
            rs = [d[f'{n}|P={P}|kf={kf}|seed={s}'] for s in SEEDS]
            its = np.array([r['it_thr'] if r['it_thr'] is not None else np.inf for r in rs], float)
            row.append(f'{np.median(its):>11.0f} ({100 * np.mean(np.isfinite(its)):3.0f}%)')

        def paired(k2):       # median over the covariances of the ratio of iterations
            ratios = []
            for s in SEEDS:
                a, b = d[f'{n}|P={P}|kf=1|seed={s}'], d[f'{n}|P={P}|kf={k2}|seed={s}']
                ia = a['it_thr'] if a['it_thr'] is not None else CAP
                ib = b['it_thr'] if b['it_thr'] is not None else CAP
                ratios.append(ia / max(ib, 1))
            return np.median(ratios)

        print(f'{n:>12} {P:>3} | ' + ' | '.join(row) + f' | {paired(2):5.1f} {paired(4):5.1f}')

    print('\nCondition number at a relative error of 1e-3 (base setting)')
    for P in [10, 15, 30]:
        for kf in KFAC:
            rs = [d[f'base|P={P}|kf={kf}|seed={s}'] for s in SEEDS]
            rs = [r for r in rs if r['reason'] == 'fine']
            print(f'  P={P:>2} K={kf}P: {len(rs):>2} runs, median {np.median([r["kappa"] for r in rs]):.1e}')
    for P in [10, 15, 30]:
        rs = [d[f'base|P={P}|kf=1|seed={s}'] for s in SEEDS]
        rs = [r for r in rs if r['reason'] == 'fine']
        if len(rs) < 5:
            continue
        x, y = np.log([r['kappa'] for r in rs]), np.log([r['it_fine'] for r in rs])
        print(f'  P={P} K=P: correlation of log condition number and log iterations to 1e-3: '
              f'{np.corrcoef(x, y)[0, 1]:.2f}')


if __name__ == '__main__':
    summary(sweep(rerun='--rerun' in sys.argv[1:]))

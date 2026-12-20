"""Reproduces Figure 4 of the paper and the numbers quoted in Section 5.4:
comparison of Algorithm 1 with existing maximum likelihood methods.

P = 15 and 300 random true covariances
    C = sum_k b_k^2 v(w_k) v(w_k)^H + 0.15^2 I,
with P frequencies uniform in [0, 2 pi) and b_k uniform in [0, 2.5]. For each
M in {10, 20, ..., 100}, M proper complex Gaussian snapshots give the sample
covariance S. The covariance depends only on the seed, so the same 300
covariances are used for every M.

Methods, all run on the same S:
  gd1, gd2  Algorithm 1 with K = P and K = 2P, with the settings and the
            stopping rule of Figure 3
  newton    Newton-type method of Cederberg (the author's package, see
            src/baselines.py)
  atom1/2   ATOM1 and ATOM2 of Aubry et al., started at the forward-backward
            averaged sample covariance, with an inner tolerance of 1e-9.
            For each data set the figure keeps the one with the lower NLL
  em        EM of Miller and Snyder with a circulant embedding of size 8P
  ref       reference MLE (src/reference_mle.py) and the CRB

Every (method, M, seed) task runs in its own single-threaded process with a
time limit, so that a solver that does not end cannot block the sweep.

Usage:
    python experiments/figure4.py             # figure from results/figure4.json
    python experiments/figure4.py --rerun     # rerun the 21,000 tasks (several hours on 30 cores)
    python experiments/figure4.py --jobs 30   # number of parallel tasks (default: all but one core)

Outputs: results/figure4.png, results/figure4.json
The times in results/figure4.json were measured with 30 parallel tasks on a
server. The times of Table 2 come from experiments/table2.py.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

P = 15
M_GRID = list(range(10, 101, 10))
N_TRIALS = 300
METHODS = ['ref', 'gd1', 'gd2', 'newton', 'atom1', 'atom2', 'em']
TIMEOUT = {'ref': 300, 'gd1': 1800, 'gd2': 1800, 'newton': 120, 'atom1': 1800, 'atom2': 1800,
           'em': 1800}                 # seconds
EM_SIZE = 8 * P

# gradient descent: settings and stopping rule of Figure 3
MAX_ITER, TOL_REL, PATIENCE, MAX_TRIALS = 30000, 1e-12, 50, 30
LR_A0, LR_F0, ALPHA, BETA = 0.3, 6e-3, 0.3, 0.5

RES_JSON = os.path.join(ROOT, 'results', 'figure4.json')
FIG_PNG = os.path.join(ROOT, 'results', 'figure4.png')


def make_data(M, seed):
    rng_c = np.random.default_rng(np.random.SeedSequence([2027, seed]))
    w = rng_c.uniform(0.0, 2 * np.pi, size=P)
    amp = rng_c.uniform(0.0, 2.5, size=P)
    rng = np.random.default_rng(np.random.SeedSequence([2027, seed, M]))
    V = np.exp(1j * np.outer(np.arange(P), w))
    C = (V * amp[None, :] ** 2) @ V.conj().T + 0.15 ** 2 * np.eye(P)
    C = 0.5 * (C + C.conj().T)
    L = np.linalg.cholesky(C)
    Z = (rng.standard_normal((M, P)) + 1j * rng.standard_normal((M, P))) / np.sqrt(2)
    X = Z @ L.T                       # rows are snapshots, E[x x^H] = C
    S = (X.T @ X.conj()) / M
    return C, X, 0.5 * (S + S.conj().T)


def mse_first_row(Chat, C):
    return float(np.mean(np.abs(Chat[0, :] - C[0, :]) ** 2))


def run_gd(S, K):
    from src.caratheodory import armijo_step, build_cov, gradients, initialize, nll
    freqs, weights = initialize(S, K)
    stable, loss_prev, it = 0, None, 0
    for it in range(MAX_ITER + 1):
        Cm, V, s = build_cov(freqs, weights, P)
        loss = nll(Cm, S)
        gw, gf = gradients(Cm, S, V, s, weights, P)
        if loss_prev is not None and (loss_prev - loss) <= TOL_REL * abs(loss):
            stable += 1
        else:
            stable = 0
        if stable >= PATIENCE or it == MAX_ITER:
            break
        loss_prev = loss
        cf, cw, ok = armijo_step(freqs, weights, S, gf, gw, loss, P, LR_F0, LR_A0,
                                 ALPHA, BETA, MAX_TRIALS)
        if not ok:
            break
        freqs, weights = np.mod(cf, 2 * np.pi), cw
    return Cm, it, bool(it == MAX_ITER)


def run_task(method, M, seed):
    from src import baselines
    C, X, S = make_data(M, seed)
    extra = {}
    t0 = time.perf_counter()
    if method == 'ref':
        from src.reference_mle import crb_first_row, mle_oracle, theta_to_lags, toeplitz_from_lags
        ref = mle_oracle(S, X)
        Chat = toeplitz_from_lags(theta_to_lags(ref['theta']))
        its = ref['iters']
        extra = dict(crb=crb_first_row(C, M), init_gap=ref['init_gap'])
    elif method in ('gd1', 'gd2'):
        Chat, its, capped = run_gd(S, P if method == 'gd1' else 2 * P)
        extra = dict(capped=capped)
    elif method == 'em':
        Chat, its, capped = baselines.em(S, EM_SIZE, MAX_ITER, TOL_REL, PATIENCE)
        extra = dict(capped=capped)
    elif method == 'atom1':
        Chat, its, inner = baselines.atom1(S, baselines.fb_init(S), seed=seed)
        extra = dict(inner=inner)
    elif method == 'atom2':
        Chat, its, inner = baselines.atom2(S, baselines.fb_init(S))
        extra = dict(inner=inner)
    elif method == 'newton':
        Chat, its = baselines.newton(X)
    else:
        raise ValueError(method)
    t = time.perf_counter() - t0
    return dict(time=t, iters=int(its), nll=baselines.nll_or_inf(Chat, S),
                mse=mse_first_row(Chat, C), **extra)


def key(method, M, seed):
    return f'{method}|M={M}|seed={seed}'


def sweep(path, methods, m_grid, n_trials, jobs, rerun=False):
    """Runs the missing tasks, each in its own process, and returns all results.
    A task that does not end in time, or that fails, gets a 'status' field."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {} if rerun or not os.path.exists(path) else json.load(open(path))
    todo = [(mt, M, s) for s in range(n_trials) for M in m_grid for mt in methods
            if key(mt, M, s) not in out]
    if not todo:
        print(f'Loaded {path} (use --rerun to recompute)')
        return out
    print(f'{len(todo)} tasks, {jobs} in parallel', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    me = os.path.join(ROOT, 'experiments', 'figure4.py')
    running, done, t_start = {}, 0, time.time()
    while todo or running:
        while todo and len(running) < jobs:
            mt, M, s = todo.pop(0)
            p = subprocess.Popen([sys.executable, me, '--task', mt, str(M), str(s)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            running[p] = (mt, M, s, time.time())
        time.sleep(0.2)
        for p in list(running):
            mt, M, s, t0 = running[p]
            if p.poll() is None and time.time() - t0 <= TIMEOUT[mt]:
                continue
            if p.poll() is None:
                p.kill()
                p.wait()
                res = dict(status='timeout', time=time.time() - t0)
            elif p.returncode != 0:
                res = dict(status='error: ' + p.stderr.read().decode()[-300:], time=time.time() - t0)
            else:
                res = json.loads(p.stdout.read().decode())
            out[key(mt, M, s)] = res
            del running[p]
            done += 1
            if done % 200 == 0:
                json.dump(out, open(path, 'w'))
                print(f'{done} done, {len(todo)} left, {time.time() - t_start:.0f}s', flush=True)
    json.dump(out, open(path, 'w'))
    return out


def ok(d):
    return d is not None and 'status' not in d


def collect(out):
    """rows[(name, M)] = one entry per data set. 'atom' is the ATOM variant
    with the lower NLL."""
    rows = {}
    for M in M_GRID:
        for s in range(N_TRIALS):
            for m in ('ref', 'gd1', 'gd2', 'newton', 'em'):
                rows.setdefault((m, M), []).append(out[key(m, M, s)])
            a = [out[key(v, M, s)] for v in ('atom1', 'atom2')]
            a = [x for x in a if ok(x) and math.isfinite(x['nll'])]
            rows.setdefault(('atom', M), []).append(min(a, key=lambda x: x['nll']) if a
                                                    else dict(status='failed'))
    return rows


def mean_mse(rows, name, M):
    if name == 'crb':
        return float(np.mean([d['crb'] for d in rows[('ref', M)]]))
    return float(np.mean([d['mse'] for d in rows[(name, M)] if ok(d)]))


LABELS = [('gd2', 'GD, $K=2P$ (ours)'), ('gd1', 'GD, $K=P$ (ours)'), ('newton', 'Newton'),
          ('atom', 'ATOM'), ('em', 'EM')]
# viridis positions as in Figure 3: K = P at 0.05 and K = 2P at 0.83
VIRIDIS_POS = [0.83, 0.05, 0.30, 0.50, 0.65]
MARKERS = ['o', 's', '^', 'D', 'v']


def make_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10.5,
                         'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5})
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    sizes = [9, 8, 8, 8, 8]
    zorders = [7, 6, 5, 4, 3]                       # gradient descent drawn on top
    colors = [plt.cm.viridis(v) for v in VIRIDIS_POS]
    for (m, lab), c, mk, ms, z in zip(LABELS, colors, MARKERS, sizes, zorders):
        ax.plot(M_GRID, [mean_mse(rows, m, M) for M in M_GRID], color=c, lw=1.8, marker=mk,
                ms=ms, mfc='white', mec=c, mew=1.8, label=lab, zorder=z)
    ax.plot(M_GRID, [mean_mse(rows, 'crb', M) for M in M_GRID], color='0.45', lw=1.6,
            ls=':', label='CRB', zorder=2)
    ax.axvline(P, color='#c8c8c8', lw=0.9, zorder=1)
    ax.text(P + 1, 0.98, '$M=P$', transform=ax.get_xaxis_transform(), va='top', ha='left',
            color='#555555', fontsize=10)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(M_GRID)
    ax.set_xlim(M_GRID[0] - 3, M_GRID[-1] + 3)
    ax.set_xlabel('Number of samples $M$')
    ax.set_ylabel('MSE')
    ax.grid(True, which='major', color='#e5e5e5', lw=0.8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3,
              handlelength=2.6, columnspacing=1.6)
    fig.tight_layout()
    fig.savefig(FIG_PNG, dpi=300)
    plt.close(fig)
    print(f'Saved {FIG_PNG}')


def print_numbers(out, rows):
    names = ['gd2', 'gd1', 'newton', 'atom', 'em', 'ref', 'crb']
    print('Mean MSE')
    print('M    ' + ''.join(f'{n:>9s}' for n in names))
    for M in M_GRID:
        print(f'{M:<5d}' + ''.join(f'{mean_mse(rows, n, M):9.3g}' for n in names))

    gap = {n: {M: np.array([d['nll'] - r['nll'] if ok(d) else np.nan
                            for d, r in zip(rows[(n, M)], rows[('ref', M)])]) for M in M_GRID}
           for n in names[:5]}
    print('\nNewton and the reference MLE')
    print('  largest NLL difference:', f"{max(np.abs(gap['newton'][M]).max() for M in M_GRID):.1e}")
    print('  largest difference of the mean MSE:',
          f"{max(abs(mean_mse(rows, 'newton', M) - mean_mse(rows, 'ref', M)) for M in M_GRID):.1e}")
    print('  median iterations for each M:',
          ' '.join(f"{np.median([d['iters'] for d in rows[('newton', M)]]):g}" for M in M_GRID))

    print('\nGradient descent and EM: runs stopped by the iteration cap, and median iterations')
    for n in ('gd1', 'gd2', 'em'):
        print(f'  {n:4s}', ' '.join(f"{100 * np.mean([d['capped'] for d in rows[(n, M)]]):.0f}%/"
                                  f"{np.median([d['iters'] for d in rows[(n, M)]]):.0f}" for M in M_GRID))
    print('  mean MSE of the runs that met the stopping rule, and of the MLE on the same data sets')
    for n in ('gd1', 'gd2'):
        for M in (10, 20, 100):
            sel = [i for i, d in enumerate(rows[(n, M)]) if not d['capped']]
            print(f"    {n} M={M}: {np.mean([rows[(n, M)][i]['mse'] for i in sel]):.2f} and "
                  f"{np.mean([rows[('ref', M)][i]['mse'] for i in sel]):.2f} ({len(sel)} runs)")

    print('\nATOM')
    print('  data sets with an NLL above that of the MLE by more than 1, for each M:',
          ' '.join(str(int(np.sum(gap['atom'][M] > 1))) for M in M_GRID))
    for v in ('atom1', 'atom2'):
        st = [out[key(v, M, s)] for M in M_GRID for s in range(N_TRIALS)]
        print(f'  {v}: {sum(d.get("status") == "timeout" for d in st)} of {len(st)} runs reached the time limit')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == '--task':
        print(json.dumps(run_task(args[1], int(args[2]), int(args[3]))))
    else:
        jobs = int(args[args.index('--jobs') + 1]) if '--jobs' in args else max(1, os.cpu_count() - 1)
        res = sweep(RES_JSON, METHODS, M_GRID, N_TRIALS, jobs, rerun='--rerun' in args)
        rws = collect(res)
        make_figure(rws)
        print_numbers(res, rws)

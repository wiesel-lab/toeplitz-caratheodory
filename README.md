# Toeplitz Covariance Estimation via Gradient Descent on the Carathéodory Decomposition

Daniel Busbib, [Ami Wiesel](https://www.cs.huji.ac.il/~amiw/)

School of Computer Science and Engineering, The Hebrew University of Jerusalem

**[Paper (arXiv)](https://arxiv.org/abs/2511.01605)** | **[Project page](https://wiesel-lab.github.io/toeplitz-caratheodory/)**

Official implementation of *Toeplitz Covariance Estimation via Gradient Descent
on the Carathéodory Decomposition*. An earlier version of the paper is on arXiv
under the title *The Optimization Landscape of Carathéodory Decomposition of
Toeplitz Covariances* (arXiv:2511.01605).

<p align="center">
  <img src="docs/static/teaser.png" width="800" alt="Success rate of gradient descent versus the iteration budget for different numbers of atoms K">
</p>

## Abstract

We study maximum likelihood estimation of a Toeplitz covariance matrix by
gradient descent on its Carathéodory decomposition, which writes the covariance
as a non-negative combination of K steering-vector outer products. Both the
amplitudes and the frequencies are optimized. A simple example shows that
optimizing only the amplitudes on a uniform frequency grid can leave a positive
error even in the population setting, where the sample covariance equals the
true covariance. Our main result proves that this nonlinear parameterization
adds no stationary points: for any sample covariance, every stationary point
with a positive definite covariance gives a stationary point of the Toeplitz
maximum-likelihood problem. In the population setting, every such point
therefore recovers the true covariance. We also prove that gradient descent
converges to the true covariance in the population setting, and to the unique
maximum likelihood estimate when the sample covariance is close enough to the
true covariance. These guarantees hold for every K ≥ P, where P is the
dimension, including the minimal choice K = P. Empirically, overparameterization
accelerates gradient descent, while the final estimation accuracy is similar
for all tested values of K and close to the Cramér-Rao bound.

## The method in a few lines

Algorithm 1 writes the covariance as a sum of K ≥ P atoms
s(a_k) v(w_k) v(w_k)^H with softplus amplitudes s(a_k), and runs gradient
descent on the Gaussian negative log-likelihood over both the amplitudes and
the frequencies:

```python
from src.caratheodory import algorithm1

# S: P x P sample covariance with tr(S) > 0
C_hat, freqs, weights = algorithm1(S, K=2 * S.shape[0], T=5000)
```

`C_hat` is a positive definite Hermitian Toeplitz matrix. The default step
sizes are those of Figures 2 and 3: 0.3 for the amplitudes and 6e-3 for the
frequencies, with backtracking parameters alpha = 0.3 and beta = 0.5.

## Installation

```bash
git clone https://github.com/wiesel-lab/toeplitz-caratheodory.git
cd toeplitz-caratheodory
pip install -r requirements.txt
```

Tested with Python 3.13 on macOS (Apple M3 Pro).

## Reproducing the results

The raw results of the runs reported in the paper are included in `results/`.
Each script reuses them and only computes what is missing, so it regenerates
its figure or table in a few seconds. Add `--rerun` to recompute from scratch.

| Result in paper | Command | Full rerun |
|---|---|---|
| Figure 1 (fixed grid vs joint optimization) | `python experiments/figure1.py` | under a minute |
| Figure 2 (population setting, convergence vs K) | `python experiments/figure2.py` | a few minutes |
| Figure 3 (finite samples, convergence and accuracy vs K) | `python experiments/figure3.py` | about 50 minutes |
| Table 1 (per-K diagnostics) | `python experiments/table1.py` | uses the runs of Figure 3 |
| Every number quoted in Sections 5.1 to 5.3, and d > 1 in Section 4 | `python experiments/section5_numbers.py` | a few seconds |
| Section 5.3, standard and random initializations | `python experiments/initializations.py` | 180 data sets, 51 runs each |
| Figure 4 and the numbers of Section 5.4 (comparison with existing methods) | `python experiments/figure4.py` | several hours on 30 cores |
| Table 2 (run times of the methods) | `python experiments/table2.py` | about 5 minutes |
| Table 3 and the condition numbers of Appendix E (sensitivity to the step sizes) | `python experiments/table3.py` | 900 runs |
| Appendix D (the distance d of Theorem 2) | `python experiments/appendix_d.py` | about a minute, no saved results |

`python experiments/figure1.py --stage1-eta 1.0` runs Stage 1 of Figure 1 with
the larger amplitude step size of Stage 2, the check mentioned in Section 5.1.

Outputs are written to `results/`. All randomness is seeded. The full reruns
of Figures 2 and 3 run in parallel on all but one CPU core, and the times above
are for 10 parallel runs on an Apple M3 Pro. Regenerated from the included results, the figures are
identical to those in the paper, and the tables and the numbers of Section 5
match the paper. Run times depend on the machine, and on another machine
floating-point differences between numerical libraries may change the
iteration counts slightly.

A rerun of Figure 4 or Table 2 also needs the Newton-type method of Cederberg,
which is the author's package `nml-toeplitz` (version 0.1.1 in our runs). Install
it from https://github.com/dance858/Toeplitz-covariance-estimation.

## Experimental details

The paper describes the protocol in Section 5. These are the remaining details.

- **Stopping rules.**
  - Figure 1 runs a fixed number of iterations, 2,500 in Stage 1 and 2,000 in
    Stage 2. The line search has a safety limit of 200 trial steps, which is
    never reached.
  - Figure 2 stops once the relative Frobenius error is below 5e-3, or after
    80,000 iterations. The line search tries at most 25 steps per iteration,
    and this limit is never reached.
  - Figure 3 stops after 30,000 iterations, once the decrease of L is below
    1e-12 |L| for 50 consecutive iterations, or when no step satisfies the
    Armijo condition within 30 trial steps. In the last case, the run returns
    its last accepted iterate. The frequencies are kept in [0, 2π).
- **Figure 4 and Table 2** (`src/baselines.py`).
  - Gradient descent uses the settings and the stopping rule of Figure 3.
  - ATOM1 and ATOM2 are Python ports of the authors' MATLAB code. They start at
    the forward-backward averaged sample covariance and use an inner tolerance
    of 1e-9, where the authors' code uses 1e-5. The other parameters are those
    of the authors' code.
  - EM uses a circulant embedding of size 8P, starts at (tr(S) / P) I, and
    uses the stopping rule of gradient descent.
  - Every run is a separate single-threaded process with a time limit of
    1,800 seconds (120 for the Newton-type method, 300 for the reference MLE).
    ATOM1 reached the limit in 7 of its 3,000 runs. For these data sets the
    figure uses ATOM2.
  - Figure 4 ran with 30 parallel runs on a server, so the times stored in
    `results/figure4.json` are not those of Table 2. Table 2 ran on the Apple
    M3 Pro with 8 parallel runs.
- **Initializations in Section 5.3.** A random initialization draws the
  frequencies uniformly in [0, 2π) and the amplitudes uniformly in
  [0.05, 1.95] tr(S) / (P K). The cap is 20,000 iterations. The saved results
  also include M = 5 < P/2, which is not in the paper.
- **Reference MLE** (`src/reference_mle.py`). Fisher scoring in the lag
  coordinates, from two starts:
  1. the diagonally averaged sample covariance, made positive definite by
     shrinking it toward c_0 I until its smallest eigenvalue is 1e-4 c_0;
  2. a multisegment Burg estimate of order P-1.

  Each run uses an Armijo line search with c = 1e-4 and at most 40 step
  halvings, and it rejects trial points that are not positive definite. A run
  stops after 200 iterations, when g^T J_1^{-1} g < 1e-10 (2P-1), or when no
  trial step is accepted. The solution with the lower NLL is kept, and the
  reference time in Table 1 includes both starts.

  The two starts agree to within 1e-8 in NLL on 318 of the 320 data sets. The
  two exceptions are P = 15, M = P, seeds 17 and 36, with NLL differences
  1.0e-4 and 4.7e-8.
- **CRB.** tr(J^{-1}) / P, where J is the Fisher information of M snapshots
  for C_11 and the real and imaginary parts of C_12, ..., C_1P
  (`crb_first_row`).
- **Seeds.**
  - Figure 2 uses `default_rng(seed)` with seeds 1 to 50, for each P.
  - Figure 3 uses `default_rng(SeedSequence([P, M // P, trial]))` with trials
    0 to 39.
  - Figure 4 uses `default_rng(SeedSequence([2027, trial]))` for the covariance
    and `default_rng(SeedSequence([2027, trial, M]))` for the snapshots, with
    trials 0 to 299. Table 2 uses trials 0 to 9.
  - The initialization check uses `default_rng(SeedSequence([P, M, trial, 7]))`
    with trials 0 to 19.
  - Table 3 uses `default_rng(seed)` with seeds 1 to 20, for each P.

## Data

All data is synthetic and generated by the experiment scripts with fixed
seeds. There is nothing to download. See [data/README.md](data/README.md).

## Repository structure

```
src/
  caratheodory.py   Carathéodory parameterization and Algorithm 1: covariance,
                    NLL, gradients, Armijo line search, initialization
  reference_mle.py  reference MLE (Fisher scoring from two starts) and the CRB
  baselines.py      EM, ATOM1, ATOM2 and a wrapper for the Newton-type method
  data.py           random ensemble of true covariances, snapshots, sample covariance
experiments/        one script per figure and table, and the checks quoted in the text
results/            raw results of the runs reported in the paper
data/               description of the synthetic data
docs/               project page (served via GitHub Pages)
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{busbib2025optimization,
  title   = {The Optimization Landscape of {Carath\'eodory} Decomposition of {Toeplitz} Covariances},
  author  = {Busbib, Daniel and Wiesel, Ami},
  journal = {arXiv preprint arXiv:2511.01605},
  year    = {2025}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

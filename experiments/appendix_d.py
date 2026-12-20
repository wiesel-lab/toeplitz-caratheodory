"""Numerical check of Appendix D of the paper and of the remarks after
Theorem 2 on d = ||C^{-1/2} (S - C) C^{-1/2}||_F.

  1. E[d^2] = P^2 / M.
  2. d is close to P / sqrt(M), and the fraction of trials with d < 1/4 for
     M = P, 8P, 4P^2, 16P^2 and 32P^2.
  3. The distribution of d does not depend on C: the same whitened snapshots
     give the same d for two different covariances.

Usage:
    python experiments/appendix_d.py    # about a minute, prints a table
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data import random_covariance


def d_of(C, S):
    w, U = np.linalg.eigh(C)
    Cmh = (U / np.sqrt(w)) @ U.conj().T
    return float(np.linalg.norm(Cmh @ (S - C) @ Cmh))


def main():
    rng = np.random.default_rng(0)
    trials = 2000
    print(f"{'P':>4} {'M':>7} {'E[d^2] sim':>11} {'P^2/M':>9} {'d med':>7} {'P/sqrtM':>8} {'P(d<1/4)':>9}")
    for P in [4, 15, 30]:
        for M in [P, 8 * P, 4 * P * P, 16 * P * P, 32 * P * P]:
            ds = []
            for _ in range(trials if M < 20000 else 300):
                Z = (rng.standard_normal((M, P)) + 1j * rng.standard_normal((M, P))) / np.sqrt(2)
                W = (Z.T @ Z.conj()) / M - np.eye(P)      # C^{-1/2} S C^{-1/2} - I
                ds.append(np.linalg.norm(W))
            ds = np.array(ds)
            print(f"{P:>4} {M:>7} {np.mean(ds**2):>11.4f} {P*P/M:>9.4f} {np.median(ds):>7.3f} "
                  f"{P/np.sqrt(M):>8.3f} {np.mean(ds < 0.25):>9.2f}", flush=True)
    # the same whitened snapshots with two different covariances
    P, M = 15, 60
    Z = (rng.standard_normal((M, P)) + 1j * rng.standard_normal((M, P))) / np.sqrt(2)
    out = []
    for seed in [1, 2]:
        C = random_covariance(P, np.random.default_rng(seed))
        w, U = np.linalg.eigh(C)
        Ch = (U * np.sqrt(w)) @ U.conj().T
        X = Z @ Ch.T                                       # rows x_m = C^{1/2} z_m
        S = (X.T @ X.conj()) / M
        out.append((d_of(C, S), np.linalg.cond(C)))
    print('same whitened snapshots, two covariances: d =',
          [f'{a:.6f} (condition number {b:.0f})' for a, b in out])


if __name__ == '__main__':
    main()

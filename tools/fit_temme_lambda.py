"""Fit the rational z(eta) that fast_gamma's Temme method uses in float32.

Temme's (1992) gamma quantile needs the root z = ln(lambda) of
``1/2 eta^2 = lambda - 1 - ln(lambda)`` with ``sign(lambda - 1) = sign(eta)``.
This fits ``z ~= eta * P(eta) / Q(eta)``, ``Q(0) = 1``, on ``|eta| <= 3.6`` by
linearized least squares with Lawson reweighting toward the minimax error, and
prints the coefficients for ``_LOG_LAMBDA_P`` and ``_LOG_LAMBDA_Q`` in
``pypomp/random/gamma.py``.

Usage: python tools/fit_temme_lambda.py [--range 3.6] [--degrees 6 5]
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import lambertw


def log_lambda(eta: np.ndarray) -> np.ndarray:
    """The root z = ln(lambda) in float64, from Lambert W and Newton polishing."""
    c = -np.exp(-(1.0 + 0.5 * eta * eta))
    lam = np.where(eta < 0, -lambertw(c, 0).real, -lambertw(c, -1).real)
    z = np.log(np.maximum(lam, 1e-300))
    # Both branches of W lose precision near eta = 0; use the series there.
    small = np.abs(eta) < 0.05
    z = np.where(small, eta - eta**2 / 3 + 7 * eta**3 / 36 - 73 * eta**4 / 540, z)
    for _ in range(6):
        f = np.expm1(z) - z - 0.5 * eta * eta
        g = np.expm1(z)
        ok = np.abs(g) > 1e-8
        z = np.where(ok, z - f / np.where(ok, g, 1.0), z)
    return z


def fit(m: int, n: int, eta_max: float, iters: int = 30):
    """Return (max |dz|, P ascending, Q ascending) for P of degree m, Q of degree n."""
    eta = np.cos(np.linspace(0, np.pi, 6000)) * eta_max
    z = log_lambda(eta)
    w = np.ones_like(eta)
    best = None
    for _ in range(iters):
        a = np.column_stack(
            [eta * eta**k for k in range(m + 1)]
            + [-z * eta**k for k in range(1, n + 1)]
        )
        sol = np.linalg.lstsq(a * w[:, None], z * w, rcond=None)[0]
        p, q = sol[: m + 1], np.concatenate([[1.0], sol[m + 1 :]])
        den = np.polyval(q[::-1], eta)
        err = eta * np.polyval(p[::-1], eta) / den - z
        worst = np.abs(err).max()
        if best is None or worst < best[0]:
            best = (worst, p, q)
        w = w * np.abs(err) ** 0.5 + 1e-30
        w = w / np.abs(den)
        w /= w.max()
    assert best is not None
    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit the rational z(eta) for fast_gamma's Temme method."
    )
    parser.add_argument("--range", type=float, default=3.6, dest="eta_max")
    parser.add_argument("--degrees", type=int, nargs=2, default=(6, 5))
    args = parser.parse_args()
    m, n = args.degrees
    worst, p, q = fit(m, n, args.eta_max)
    grid = np.linspace(-args.eta_max, args.eta_max, 200001)
    print(f"max |dz| = {worst:.2e} on |eta| <= {args.eta_max}")
    print(f"min Q = {np.polyval(q[::-1], grid).min():.3f}")
    print("P =", p.tolist())
    print("Q =", q.tolist())


if __name__ == "__main__":
    main()

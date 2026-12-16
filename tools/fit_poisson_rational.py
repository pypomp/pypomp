"""Derive shared-denominator rational coefficients for ``pypomp.random.poisson``.

Fits the shared-denominator rational approximations on ``s in [-1.3, 6.0]`` for
Giles's (2016) asymptotic inverse Poisson CDF:

.. math::
    r(s) = 1 + s + \\frac{s^2}{6} + s^3 \\frac{P_r(s)}{Q(s)}, \\quad
    T(s) = \\frac{P_T(s)}{Q(s)}, \\quad
    C(s) = \\frac{P_C(s)}{Q(s)^2},

where ``P_r``, ``P_T``, ``P_C`` have degree 6 and ``Q`` has degree 4 with
``Q(0) = 1``.

- Stage 1 jointly fits ``(P_r, P_T, Q)`` on ``np.linspace(-1.3, 6.0, 4000)``
  via Sanathanan-Koerner iteration minimizing
  ``||s^3 P_r/Q - (r - 1 - s - s^2/6)||_2^2 + ||P_T/Q - T||_2^2``.
- Stage 2 computes the ``O(1 / lam)`` correction ``C(s)`` via Richardson
  extrapolation of exact incomplete-gamma inversions and fits ``P_C / Q^2``
  on the combined Chebyshev + central uniform grid via 30 IRLS minimax steps.

References
----------
- Giles, Michael B. "Algorithm 955: Approximation of the Inverse Poisson
  Cumulative Distribution Function." *ACM Transactions on Mathematical Software*
  42, no. 1 (2016): 1–22. https://doi.org/10.1145/2699466.
- Sanathanan, C. K., and J. Koerner. "Transfer Function Synthesis as a Ratio of
  Two Complex Polynomials." *IEEE Transactions on Automatic Control* 8, no. 1
  (1963): 56–58. https://doi.org/10.1109/TAC.1963.1105517.

Usage
-----
    python tools/fit_poisson_rational.py
    python tools/fit_poisson_rational.py --check
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special

S_MIN = -1.3
S_MAX = 6.0


def exact_r(s: float) -> float:
    """Invert ``2 (1 - r + r ln r) = s^2`` for ``r(s)``."""
    if abs(s) < 1e-12:
        return 1.0
    if s <= -float(np.sqrt(2.0)):
        return 0.0
    r = max(1e-6, 1.0 + s + s * s / 6.0)
    for _ in range(30):
        t = float(np.log(r))
        val = 2.0 * (1.0 - r + r * t)
        s2 = float(np.sqrt(max(val, 0.0)))
        if r < 1.0:
            s2 = -s2
        dr = (s2 - s) * s2 / t
        r = max(1e-12, r - dr)
        if abs(dr) < 1e-15 * r:
            break
    return r


def exact_T(s: float, r: float) -> float:
    """Evaluate the ``O(1)`` Temme/Giles correction ``T(s)``."""
    if abs(s) < 1e-6:
        return 1.0 / 3.0 - s / 36.0 + s * s / 540.0 - s**3 / 45360.0
    t = float(np.log(r))
    return float(np.log(abs(s) * np.sqrt(r) / abs(r - 1.0))) / t


def exact_C_asymptotic(s: float) -> float:
    """Compute the ``O(1 / lam)`` correction ``C(s)`` via Richardson extrapolation."""
    r = exact_r(s)
    T = exact_T(s, r)

    def c_at_lam(lam: float) -> float:
        z = s * float(np.sqrt(lam))
        guess = max(1e-3, lam * r + T)
        if z <= 0.0:
            target = float(special.ndtr(z))

            def f(a: float) -> float:
                return float(special.gammaincc(a, lam)) - target
        else:
            target = float(special.ndtr(-z))

            def f(a: float) -> float:
                return target - float(special.gammainc(a, lam))

        lo = max(1e-9, guess - 1.0)
        hi = guess + 1.0
        while f(lo) > 0.0:
            lo *= 0.5
        while f(hi) < 0.0:
            hi = hi * 1.5 + 1.0
        a_sol = float(optimize.brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
        return lam * (a_sol - (lam * r + T))

    if abs(s) < 0.05:
        lam1, lam2 = 200.0, 400.0
    else:
        lam2 = max(20.0, min(400.0, (25.0 / abs(s)) ** 2))
        lam1 = 0.5 * lam2
    return 2.0 * c_at_lam(lam2) - c_at_lam(lam1)


def fit_pr_pt_q(
    n_grid: int = 4000, n_sk_iters: int = 20
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    float,
    float,
]:
    """Jointly fit ``(P_r, P_T, Q)`` via Sanathanan-Koerner iteration."""
    s = np.linspace(S_MIN, S_MAX, n_grid, dtype=np.float64)
    r_vals = np.array([exact_r(float(sv)) for sv in s], dtype=np.float64)
    T_vals = np.array(
        [exact_T(float(sv), float(rv)) for sv, rv in zip(s, r_vals, strict=True)],
        dtype=np.float64,
    )
    rhs_r = r_vals - (1.0 + s + s * s / 6.0)
    s3 = s**3

    V7 = np.vander(s, N=7)
    V4 = np.vander(s, N=5)[:, :-1]

    Q_prev = np.ones_like(s)
    x = np.zeros(18, dtype=np.float64)
    q = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for _ in range(n_sk_iters):
        w = 1.0 / Q_prev
        A = np.zeros((2 * n_grid, 18), dtype=np.float64)
        A[:n_grid, :7] = (w * s3)[:, None] * V7
        A[:n_grid, 14:] = (-w * rhs_r)[:, None] * V4
        A[n_grid:, 7:14] = w[:, None] * V7
        A[n_grid:, 14:] = (-w * T_vals)[:, None] * V4
        b = np.concatenate([w * rhs_r, w * T_vals])
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        q = np.append(x[14:], 1.0)
        Q_prev = np.polyval(q, s)

    pr = x[:7]
    pt = x[7:14]
    inv_q = 1.0 / np.polyval(q, s)
    max_dr = float(np.max(np.abs(s3 * np.polyval(pr, s) * inv_q - rhs_r)))
    max_dT = float(np.max(np.abs(np.polyval(pt, s) * inv_q - T_vals)))
    return (
        tuple(float(c) for c in pr),
        tuple(float(c) for c in pt),
        tuple(float(c) for c in q),
        max_dr,
        max_dT,
    )


def fit_pc(
    q_coeffs: tuple[float, ...],
    deg: int = 6,
    n_irls_iters: int = 30,
) -> tuple[tuple[float, ...], float, float]:
    """Fit ``P_C(s) / Q(s)^2`` on ``[-1.3, 6.0]`` via IRLS minimax."""
    theta = np.linspace(0.0, np.pi, 220)
    s_grid = 0.5 * (S_MIN + S_MAX) + 0.5 * (S_MAX - S_MIN) * np.cos(theta)
    s_extra = np.linspace(-1.25, 2.5, 160)
    s_all = np.unique(np.concatenate([s_grid, s_extra]))

    C_vals = np.array([exact_C_asymptotic(float(sv)) for sv in s_all], dtype=np.float64)
    Q_vals = np.polyval(np.asarray(q_coeffs, dtype=np.float64), s_all)
    Q2_vals = Q_vals * Q_vals

    A = np.vander(s_all, N=deg + 1) / Q2_vals[:, None]
    weights = np.where((s_all >= -1.0) & (s_all <= 2.5), 5.0, 1.0)
    w_irls: NDArray[np.float64] = weights.copy()
    pc = np.zeros(deg + 1, dtype=np.float64)
    for _ in range(n_irls_iters):
        sw = np.sqrt(w_irls)
        pc, *_ = np.linalg.lstsq(A * sw[:, None], C_vals * sw, rcond=None)
        resid = np.abs(A @ pc - C_vals) * weights
        w_irls = weights / np.maximum(resid, 1e-9)

    err = np.abs(A @ pc - C_vals)
    mask_mid = (s_all >= -1.0) & (s_all <= 2.5)
    return (
        tuple(float(c) for c in pc),
        float(err.max()),
        float(err[mask_mid].max()),
    )


def format_tuple(name: str, coeffs: tuple[float, ...]) -> str:
    lines = [f"{name}: tuple[float, ...] = ("]
    for c in coeffs:
        lines.append(f"    {c!r},")
    lines.append(")")
    return "\n".join(lines)


def _eval_constant_expr(node: ast.AST) -> object:
    """Safely evaluate tuple/numeric AST expressions."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_eval_constant_expr(elt) for elt in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _eval_constant_expr(node.operand)
        assert isinstance(val, (int, float))
        return -val
    raise ValueError(f"Unsupported AST node: {ast.dump(node)}")


def load_coeffs_from_file(path: Path) -> dict[str, tuple[float, ...]]:
    """Parse ``_GILES_PR``, ``_GILES_PT``, ``_GILES_PC``, ``_GILES_Q`` from a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"_GILES_PR", "_GILES_PT", "_GILES_PC", "_GILES_Q"}
    found: dict[str, tuple[float, ...]] = {}
    for stmt in tree.body:
        target_name: str | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            target_name = stmt.target.id
            value = stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t0 = stmt.targets[0]
            if isinstance(t0, ast.Name):
                target_name = t0.id
                value = stmt.value
        if target_name in wanted and value is not None:
            found[target_name] = _eval_constant_expr(value)  # type: ignore[assignment]
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare fitted coefficients against pypomp/random/poisson.py (or --target-file).",
    )
    parser.add_argument(
        "--target-file",
        type=Path,
        default=None,
        help="Optional path to a poisson.py file to verify against.",
    )
    args = parser.parse_args()

    pr, pt, q, max_dr, max_dT = fit_pr_pt_q()
    pc, max_dc_all, max_dc_mid = fit_pc(q)

    roots = np.sort(np.real(np.roots(np.asarray(q, dtype=np.float64))))
    print(f"max |dr| on [{S_MIN}, {S_MAX}]:       {max_dr:.3e}")
    print(f"max |dT| on [{S_MIN}, {S_MAX}]:       {max_dT:.3e}")
    print(
        f"max |dC| on [{S_MIN}, {S_MAX}]:       {max_dc_all:.3e} ([-1, 2.5]: {max_dc_mid:.3e})"
    )
    print(
        f"roots of Q(s): {np.array2string(roots, precision=6)} (all < -sqrt(2)={-np.sqrt(2.0):.4f}: {bool(np.all(roots < -np.sqrt(2.0)))})"
    )
    print()
    print(format_tuple("_GILES_PR", pr))
    print(format_tuple("_GILES_PT", pt))
    print(format_tuple("_GILES_PC", pc))
    print(format_tuple("_GILES_Q", q))

    if args.check:
        target_path = (
            args.target_file
            if args.target_file is not None
            else Path(__file__).resolve().parent.parent
            / "pypomp"
            / "random"
            / "poisson.py"
        )
        ref = load_coeffs_from_file(target_path)

        diff_pr = max(abs(a - b) for a, b in zip(pr, ref["_GILES_PR"], strict=True))
        diff_pt = max(abs(a - b) for a, b in zip(pt, ref["_GILES_PT"], strict=True))
        diff_q = max(abs(a - b) for a, b in zip(q, ref["_GILES_Q"], strict=True))
        diff_pc = max(abs(a - b) for a, b in zip(pc, ref["_GILES_PC"], strict=True))

        pc_from_ref_q, _, _ = fit_pc(ref["_GILES_Q"])
        diff_pc_ref_q = max(
            abs(a - b) for a, b in zip(pc_from_ref_q, ref["_GILES_PC"], strict=True)
        )

        print()
        print(
            f"Check vs {target_path} (end-to-end): "
            f"max|dPR|={diff_pr:.3e}, max|dPT|={diff_pt:.3e}, "
            f"max|dQ|={diff_q:.3e}, max|dPC|={diff_pc:.3e}"
        )
        print(
            f"Check _GILES_PC given checked-in _GILES_Q: max|dPC|={diff_pc_ref_q:.3e}"
        )
        if diff_pc_ref_q > 1e-12 or diff_q > 1e-4 or max_dr > 3e-7 or max_dT > 7e-7:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

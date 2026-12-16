"""Derive rational approximation coefficients for ``pypomp.random.gamma``.

Fits a globally pole-free bivariate rational approximation in Horner-in-``u``
of Horner-in-``t`` form to the normalized log-quantile of ``Gamma(a, 1)``:

.. math::
    z(t, u) = \\ln\\!\\left(\\frac{F_{\\Gamma(a, 1)}^{-1}(\\Phi(x))}{a}\\right)
    \\approx \\frac{P(t, u)}{Q(t, u)}, \\qquad
    t = \\frac{x}{\\sqrt{a}}, \\quad u = \\frac{1}{a},

with degree profiles ``p_degs = (8, 7, 5, 3)`` and ``q_degs = (4, 3, 2)``
(``Q(0, 0) = 1``), constrained via nullspace projection to match the exact
leading asymptotic Taylor terms in ``(t, u)`` and solved with Sanathanan-Koerner
plus IRLS weighting over ``a >= 3.0``, ``|x| <= 6.6``.

References
----------
- Temme, N. M. "Asymptotic Inversion of Incomplete Gamma Functions."
  *Mathematics of Computation* 58, no. 198 (1992): 755–64.
  https://doi.org/10.2307/2153214.
- Sanathanan, C. K., and J. Koerner. "Transfer Function Synthesis as a Ratio of
  Two Complex Polynomials." *IEEE Transactions on Automatic Control* 8, no. 1
  (1963): 56–58. https://doi.org/10.1109/TAC.1963.1105517.

Usage
-----
    python tools/fit_gamma_rational.py
    python tools/fit_gamma_rational.py --check
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray
from scipy import stats

P_DEGS: tuple[int, ...] = (8, 7, 5, 3)
Q_DEGS: tuple[int, ...] = (4, 3, 2)


def exact_asymptotics_log() -> dict[tuple[int, int], float]:
    """Compute exact leading Taylor coefficients of ``z(t, u)`` in rational arithmetic.

    Uses the implicit saddlepoint equation ``exp(z_0) - 1 - z_0 = t^2 / 2`` for
    the ``u^0`` series and Temme's ``epsilon_1(t)``, ``epsilon_2(0)`` expansion
    for the ``u^1`` and ``u^2`` terms.
    """
    n_order = 10
    a = [Fraction(0)] * (n_order + 2)
    a[1] = Fraction(1)

    def poly_mul(p: list[Fraction], q: list[Fraction], deg: int) -> list[Fraction]:
        out = [Fraction(0)] * (deg + 1)
        for i in range(deg + 1):
            if p[i] == 0:
                continue
            for j in range(deg + 1 - i):
                out[i + j] += p[i] * q[j]
        return out

    for k in range(2, n_order + 1):
        m = k + 1
        z_pow = list(a)
        fact = Fraction(1)
        coeff_m = Fraction(0)
        for r in range(2, m + 1):
            fact *= r
            z_pow = poly_mul(z_pow, a, m)
            coeff_m += z_pow[m] / fact
        a[k] = -coeff_m

    e1 = [Fraction(-1, 3), Fraction(1, 36), Fraction(1, 1620), Fraction(-7, 6480)]
    e2_0 = Fraction(-7, 405)
    zp = [Fraction(k) * a[k] for k in range(1, n_order + 1)]
    zpp_0 = Fraction(2) * a[2]
    u1 = poly_mul(zp[:4], e1, 3)
    u2_0 = zp[0] * e2_0 + Fraction(1, 2) * zpp_0 * e1[0] * e1[0]

    exact: dict[tuple[int, int], float] = {}
    for k in range(7):
        exact[(k, 0)] = float(a[k])
    for k in range(4):
        exact[(k, 1)] = float(u1[k])
    exact[(0, 2)] = float(u2_0)
    return exact


def build_grid(
    a_min: float = 3.0,
    x_fit: float = 6.6,
    n_u: int = 56,
    n_x: int = 161,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Construct the Chebyshev-clustered ``(u, x)`` fitting grid and exact quantiles."""
    u_max = 1.0 / a_min
    s = np.linspace(0.0, 1.0, n_u)
    u_vals = u_max * (0.5 * (1.0 - np.cos(np.pi * s)))
    u_vals[0] = 1e-7
    k = np.linspace(0.0, 1.0, n_x)
    x_vals = -x_fit * np.cos(np.pi * k)
    U, X = np.meshgrid(u_vals, x_vals, indexing="ij")
    A = 1.0 / U
    T = X * np.sqrt(U)
    P = np.asarray(stats.norm.cdf(X), dtype=np.float64)
    Q_ex = np.asarray(stats.gamma.ppf(P, A), dtype=np.float64)
    return U, X, A, T, Q_ex


def eval_u_outer_poly(
    polys: tuple[tuple[float, ...], ...],
    t: NDArray[np.float64],
    u: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Evaluate ``sum_j u**j * P_j(t)`` by Horner's rule."""
    res: NDArray[np.float64] | None = None
    for j in range(len(polys) - 1, -1, -1):
        pj = polys[j]
        v = np.full_like(t, pj[0], dtype=np.float64)
        for c in pj[1:]:
            v = v * t + c
        res = v if res is None else res * u + v
    assert res is not None
    return res


def check_global_poles(
    q_polys: tuple[tuple[float, ...], ...], u_max: float
) -> tuple[float, bool]:
    """Verify ``Q(t, u) > 0`` for all real ``t`` and ``u in [0, u_max]``."""
    uu = np.linspace(0.0, u_max, 401)
    max_deg = max(len(p) - 1 for p in q_polys)
    glob_pos = True
    min_val = np.inf

    for u in uu:
        c_t = np.zeros(max_deg + 1, dtype=np.float64)
        for j, pj in enumerate(q_polys):
            dj = len(pj) - 1
            c_t[max_deg - dj :] += np.asarray(pj, dtype=np.float64) * (float(u) ** j)
        nz = np.nonzero(np.abs(c_t) > 1e-15)[0]
        if len(nz) == 0:
            return 0.0, False
        c_t = c_t[nz[0] :]
        deg = len(c_t) - 1
        if deg % 2 == 1 or c_t[0] <= 0.0:
            glob_pos = False
        roots = np.roots(c_t)
        if np.any(np.abs(roots.imag) < 1e-7):
            glob_pos = False
        dc = np.polyder(c_t)
        cr = np.roots(dc)
        pts = np.concatenate(
            [cr[np.abs(cr.imag) < 1e-7].real, np.array([-10.0, 0.0, 10.0])]
        )
        min_val = min(min_val, float(np.min(np.polyval(c_t, pts))))

    return float(min_val), glob_pos


def fit_gamma_rational(
    a_min: float = 3.0,
    x_fit: float = 6.6,
    n_u: int = 56,
    n_x: int = 161,
    p_degs: tuple[int, ...] = P_DEGS,
    q_degs: tuple[int, ...] = Q_DEGS,
    x_bulk: float = 5.5,
    reg_q: float = 0.0,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Fit ``P(t, u) / Q(t, u)`` in Horner-in-``u``-of-``t`` form."""
    exact_log = exact_asymptotics_log()
    U, X, A, T, Q_ex = build_grid(a_min=a_min, x_fit=x_fit, n_u=n_u, n_x=n_x)

    Y = np.log(Q_ex / A).ravel()
    Tv = T.ravel()
    Uv = U.ravel()

    t_scale = float(np.max(np.abs(Tv)))
    u_scale = float(np.max(Uv))
    Ts = Tv / t_scale
    Us = Uv / u_scale

    p_idx = [(i, j) for j, dj in enumerate(p_degs) for i in range(dj + 1)]
    q_idx = [
        (i, j)
        for j, dj in enumerate(q_degs)
        for i in range(dj + 1)
        if not (i == 0 and j == 0)
    ]
    p_map = {idx: k for k, idx in enumerate(p_idx)}
    q_map = {idx: k for k, idx in enumerate(q_idx)}
    n_p = len(p_idx)
    n_q = len(q_idx)

    Mp = np.stack([(Ts**i) * (Us**j) for (i, j) in p_idx], axis=1)
    Mq = np.stack([(Ts**i) * (Us**j) for (i, j) in q_idx], axis=1)

    ex_s = {k: v * (t_scale ** k[0]) * (u_scale ** k[1]) for k, v in exact_log.items()}
    monomials = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (0, 2)]
    C_rows: list[NDArray[np.float64]] = []
    d_vals: list[float] = []
    for mi, mj in monomials:
        if (mi, mj) not in p_map:
            continue
        row = np.zeros(n_p + n_q, dtype=np.float64)
        row[p_map[(mi, mj)]] = 1.0
        for (qi, qj), qk in q_map.items():
            ci, cj = mi - qi, mj - qj
            if ci >= 0 and cj >= 0 and (ci, cj) in ex_s:
                row[n_p + qk] -= ex_s[(ci, cj)]
        C_rows.append(row)
        d_vals.append(ex_s[(mi, mj)])
    C = np.array(C_rows, dtype=np.float64)
    d = np.array(d_vals, dtype=np.float64)

    theta_0, _, _, _ = np.linalg.lstsq(C, d, rcond=None)
    _, s_c, vt_c = np.linalg.svd(C, full_matrices=True)
    N_null = vt_c[int(np.sum(s_c > 1e-12)) :].T

    M_full = np.concatenate([Mp, -Y[:, None] * Mq], axis=1)
    w0 = np.where(np.abs(X.ravel()) <= x_bulk, 1.0, 0.35)

    R_q = np.zeros((n_q, n_p + n_q), dtype=np.float64)
    for k, _ in enumerate(q_idx):
        R_q[k, n_p + k] = reg_q

    Q_prev = np.ones_like(Y)
    irls_w = np.ones_like(Y)
    theta = theta_0.copy()
    for it in range(20):
        eff_w = w0 * irls_w / np.maximum(np.abs(Q_prev), 0.15)
        A_data = (M_full * eff_w[:, None]) @ N_null
        rhs_data = (Y - M_full @ theta_0) * eff_w
        if reg_q > 0.0:
            A_mat = np.vstack([A_data, R_q @ N_null])
            rhs = np.concatenate([rhs_data, -R_q @ theta_0])
        else:
            A_mat = A_data
            rhs = rhs_data
        z_free, _, _, _ = np.linalg.lstsq(A_mat, rhs, rcond=None)
        theta = theta_0 + N_null @ z_free
        P_val = Mp @ theta[:n_p]
        Q_val = 1.0 + Mq @ theta[n_p:]
        Q_prev = Q_val
        if it >= 6:
            res = np.abs((P_val / Q_val - Y) * w0)
            irls_w = np.maximum(res, 1e-13) ** 0.3

    p_polys_list: list[list[float]] = []
    for j, dj in enumerate(p_degs):
        pj = [
            float(theta[p_map[(i, j)]] / ((t_scale**i) * (u_scale**j)))
            for i in range(dj, -1, -1)
        ]
        p_polys_list.append(pj)

    q_polys_list: list[list[float]] = []
    for j, dj in enumerate(q_degs):
        q_row: list[float] = []
        for i in range(dj, -1, -1):
            if i == 0 and j == 0:
                q_row.append(1.0)
            else:
                q_row.append(
                    float(theta[n_p + q_map[(i, j)]] / ((t_scale**i) * (u_scale**j)))
                )
        q_polys_list.append(q_row)

    # Pin exact leading asymptotic constants to eliminate ~1e-17 nullspace noise.
    p_polys_list[0][-1] = 0.0
    p_polys_list[0][-2] = 1.0
    p_polys_list[1][-1] = -1.0 / 3.0
    q_polys_list[0][-1] = 1.0

    return (
        tuple(tuple(pj) for pj in p_polys_list),
        tuple(tuple(qj) for qj in q_polys_list),
    )


def format_nested_tuple(
    name: str,
    polys: tuple[tuple[float, ...], ...],
    exact_reprs: dict[tuple[int, int], str],
) -> str:
    """Format coefficient table as paste-ready Python source."""
    lines = [f"{name}: tuple[tuple[float, ...], ...] = ("]
    for j, pj in enumerate(polys):
        lines.append("    (")
        for i, c in enumerate(pj):
            literal = exact_reprs.get((j, i), repr(c))
            lines.append(f"        {literal},")
        lines.append("    ),")
    lines.append(")")
    return "\n".join(lines)


def _eval_constant_expr(node: ast.AST) -> object:
    """Safely evaluate tuple/numeric AST expressions (including simple fractions)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_eval_constant_expr(elt) for elt in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _eval_constant_expr(node.operand)
        assert isinstance(val, (int, float))
        return -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _eval_constant_expr(node.left)
        right = _eval_constant_expr(node.right)
        assert isinstance(left, (int, float)) and isinstance(right, (int, float))
        return left / right
    raise ValueError(f"Unsupported AST node: {ast.dump(node)}")


def load_coeffs_from_file(
    path: Path,
) -> dict[str, tuple[tuple[float, ...], ...]]:
    """Parse ``_LOGRATIONAL_P_COEFFS`` and ``_LOGRATIONAL_Q_COEFFS`` from a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"_LOGRATIONAL_P_COEFFS", "_LOGRATIONAL_Q_COEFFS"}
    found: dict[str, tuple[tuple[float, ...], ...]] = {}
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
        help="Compare fitted coefficients against pypomp/random/gamma.py (or --target-file).",
    )
    parser.add_argument(
        "--target-file",
        type=Path,
        default=None,
        help="Optional path to a gamma.py file to verify against.",
    )
    args = parser.parse_args()

    p_polys, q_polys = fit_gamma_rational()

    min_q3, glob3 = check_global_poles(q_polys, 1.0 / 3.0)
    min_q1, glob1 = check_global_poles(q_polys, 1.0)

    x55 = np.linspace(-5.5, 5.5, 2201)
    q55_ex = np.asarray(stats.gamma.ppf(stats.norm.cdf(x55), 3.0), dtype=np.float64)
    z55 = eval_u_outer_poly(p_polys, x55 / np.sqrt(3.0), 1.0 / 3.0) / eval_u_outer_poly(
        q_polys, x55 / np.sqrt(3.0), 1.0 / 3.0
    )
    rel_err_a3 = float(np.max(np.abs(3.0 * np.exp(z55) - q55_ex) / q55_ex))

    print(f"min Q(t, u) on u in [0, 1/3]: {min_q3:.6f} (globally positive: {glob3})")
    print(f"min Q(t, u) on u in [0, 1]:   {min_q1:.6f} (globally positive: {glob1})")
    print(f"max relative quantile error at a=3.0, |x|<=5.5 (f64): {rel_err_a3:.3e}")
    print()
    print(
        format_nested_tuple(
            "_LOGRATIONAL_P_COEFFS",
            p_polys,
            {
                (0, len(p_polys[0]) - 2): "1.0",
                (0, len(p_polys[0]) - 1): "0.0",
                (1, len(p_polys[1]) - 1): "-1.0 / 3.0",
            },
        )
    )
    print()
    print(
        format_nested_tuple(
            "_LOGRATIONAL_Q_COEFFS",
            q_polys,
            {(0, len(q_polys[0]) - 1): "1.0"},
        )
    )

    if args.check:
        target_path = (
            args.target_file
            if args.target_file is not None
            else Path(__file__).resolve().parent.parent
            / "pypomp"
            / "random"
            / "gamma.py"
        )
        ref = load_coeffs_from_file(target_path)
        ref_p = ref["_LOGRATIONAL_P_COEFFS"]
        ref_q = ref["_LOGRATIONAL_Q_COEFFS"]
        diff_p = max(
            abs(a - b)
            for row_a, row_b in zip(p_polys, ref_p, strict=True)
            for a, b in zip(row_a, row_b, strict=True)
        )
        diff_q = max(
            abs(a - b)
            for row_a, row_b in zip(q_polys, ref_q, strict=True)
            for a, b in zip(row_a, row_b, strict=True)
        )
        print()
        print(f"Check vs {target_path}: max|dP|={diff_p:.3e}, max|dQ|={diff_q:.3e}")
        if max(diff_p, diff_q) > 1e-12:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

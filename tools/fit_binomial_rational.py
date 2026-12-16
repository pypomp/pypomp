"""Derive bivariate rational approximation coefficients for ``pypomp.random.binom``.

Fits the parity-constrained shared-denominator bivariate rational approximation
(model ``LeanC(Q3, Pr5, Pt5, Pc3; Q0=1)``) to Temme's uniform incomplete-beta
inversion for ``N = n + 1``, ``d = 1 - 2p in [0, 1]``, and
``tau = z / sqrt(N p q)`` on the hugging domain
``tau in [-2.10 + 0.80 d, 2.20 + 2.20 d + 0.60 d^2]``:

.. math::
    r_0(\\tau, d) = p + p q \\left(\\tau + \\frac{d}{6}\\tau^2
        + \\tau^3 \\frac{P_r(\\tau, d)}{Q(\\tau, d)}\\right), \\quad
    T(\\tau, d) = \\frac{P_T(\\tau, d)}{Q(\\tau, d)}, \\quad
    C(\\tau, d) = \\frac{P_C(\\tau, d)}{Q(\\tau, d)^2}.

Leading ``tau -> 0`` asymptotics are enforced analytically, ``Q(tau, d)`` is
jointly fitted with ``P_r`` and ``P_T`` via trust-region nonlinear least
squares with IRLS reweighting and a positivity barrier, and ``P_C / Q^2`` is
then fitted by IRLS weighted linear least squares.

References
----------
- Temme, N. M. "Asymptotic Inversion of the Incomplete Beta Function." *Journal
  of Computational and Applied Mathematics* 41, no. 1–2 (1992): 145–57.
  https://doi.org/10.1016/0377-0427(92)90244-R.

Usage
-----
    python tools/fit_binomial_rational.py
    python tools/fit_binomial_rational.py --check
    python tools/fit_binomial_rational.py --check --target-file path/to/binom.py
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special, stats

BivarTable = tuple[tuple[bool, tuple[float, ...]], ...]


def kl_bernoulli(r: float, p: float) -> float:
    """Bernoulli KL divergence ``D_KL(r || p)``."""
    return float(r * np.log(r / p) + (1.0 - r) * np.log((1.0 - r) / (1.0 - p)))


def solve_r0_scalar(tau: float, p: float) -> float:
    """Invert ``D_KL(r || p) = (1/2) tau^2 p (1 - p)`` for ``r0(tau, p)``."""
    if abs(tau) < 1e-13:
        return p
    if p == 0.0:
        target = 0.5 * tau * tau
        if tau < 0.0:
            if target >= 1.0:
                return 0.0
            return float(
                optimize.brentq(
                    lambda r: r * np.log(r) + 1.0 - r - target,
                    1e-15,
                    1.0,
                    xtol=1e-15,
                )
            )
        hi = 1.0 + tau + tau * tau
        while hi * np.log(hi) + 1.0 - hi < target:
            hi *= 2.0
        return float(
            optimize.brentq(
                lambda r: r * np.log(r) + 1.0 - r - target,
                1.0,
                hi,
                xtol=1e-15,
            )
        )
    q = 1.0 - p
    pq = p * q
    target = 0.5 * tau * tau * pq
    if tau < 0.0:
        if target >= -np.log(q):
            return 0.0
        return float(
            optimize.brentq(
                lambda r: kl_bernoulli(r, p) - target,
                1e-15,
                p,
                xtol=1e-15,
            )
        )
    if target >= -np.log(p):
        return 1.0
    return float(
        optimize.brentq(
            lambda r: kl_bernoulli(r, p) - target,
            p,
            1.0 - 1e-15,
            xtol=1e-15,
        )
    )


def exact_cont_x(u: float, n: int, p: float) -> float:
    """Continuous incomplete-beta inverse ``I_{1-p}(n + 1 - x, x) = u``."""
    return float(
        optimize.brentq(
            lambda x: float(special.betainc(n + 1.0 - x, x, 1.0 - p)) - u,
            1e-12,
            n + 1.0 - 1e-12,
            xtol=1e-14,
        )
    )


def exact_C_scalar(tau: float, p: float) -> float:
    """Compute the ``O(1 / (N p q))`` correction ``C(tau, d)`` numerically."""
    d = 1.0 - 2.0 * p
    if abs(tau) < 1e-7:
        return -d * (9.0 - d * d) / 405.0
    p_eff = 1e-5 if p == 0.0 else p
    q_eff = 1.0 - p_eff
    pq_eff = p_eff * q_eff
    Npq_target = min(300.0, (5.8 / max(abs(tau), 0.1)) ** 2)
    Npq_target = max(Npq_target, 12.0)
    N = max(round(Npq_target / pq_eff), 40)
    n = N - 1
    z = tau * float(np.sqrt(N * pq_eff))
    if abs(z) > 7.0:
        return float("nan")
    u = float(stats.norm.cdf(z))
    if u <= 1e-13 or u >= 1.0 - 1e-13:
        return float("nan")
    x_true = exact_cont_x(u, n, p_eff)
    r = solve_r0_scalar(tau, p_eff)
    if r <= 1e-10 or r >= 1.0 - 1e-10:
        return float("nan")
    s = tau * float(np.sqrt(pq_eff))
    g = abs(s) * float(np.sqrt(r * (1.0 - r))) / abs(r - p_eff)
    L = float(np.log((r * q_eff) / (p_eff * (1.0 - r))))
    T = float(np.log(g)) / L
    return (N * pq_eff) * (x_true - (N * r + T))


def tau_lo_fn(d: float) -> float:
    return -2.10 + 0.80 * d


def tau_hi_fn(d: float) -> float:
    return 2.20 + 2.20 * d + 0.60 * d * d


def aniso_terms_capped(
    max_tau: int,
    max_d_fn: Callable[[int], int],
    parity: int,
    min_a: int = 0,
) -> list[tuple[int, int]]:
    """Generate parity-constrained ``(a, b)`` monomial exponents for ``tau^a d^b``."""
    res: list[tuple[int, int]] = []
    for a in range(min_a, max_tau + 1):
        b_start = (parity - a) % 2
        md = max_d_fn(a)
        for b in range(b_start, md + 1, 2):
            res.append((a, b))
    return res


def build_mat(
    tau: NDArray[np.float64],
    d: NDArray[np.float64],
    tlist: list[tuple[int, int]],
) -> NDArray[np.float64]:
    return np.column_stack([(tau**a) * (d**b) for a, b in tlist])


def pack_bivar_table(by_a: dict[int, dict[int, float]]) -> BivarTable:
    """Pack ``{a: {b: coeff}}`` into descending-``tau`` ``(is_odd_d, coeffs_in_d2)`` rows."""
    max_a = max(by_a.keys())
    table: list[tuple[bool, tuple[float, ...]]] = []
    for a in range(max_a, -1, -1):
        bd = by_a.get(a, {})
        max_b = max(bd.keys())
        is_odd = (max_b % 2) == 1
        start = 1 if is_odd else 0
        cs = tuple(float(bd.get(b, 0.0)) for b in range(max_b, start - 1, -2))
        table.append((is_odd, cs))
    return tuple(table)


def fit_binomial_rational() -> tuple[
    BivarTable, BivarTable, BivarTable, BivarTable, float
]:
    """Fit ``_RAT_Q``, ``_RAT_PR``, ``_RAT_PT``, ``_RAT_PC`` and return ``min Q``."""
    d_vals = np.linspace(0.0, 1.0, 21)
    pts_tau_l: list[float] = []
    pts_d_l: list[float] = []
    pts_Gr_l: list[float] = []
    pts_T_l: list[float] = []
    pts_C_l: list[float] = []
    pts_prox_l: list[float] = []

    for d_val in d_vals:
        d = float(d_val)
        p = 0.5 * (1.0 - d)
        q = 0.5 * (1.0 + d)
        pq = p * q
        lo = tau_lo_fn(d)
        hi = tau_hi_fn(d)
        s_u = np.linspace(-1.0, 1.0, 35)
        taus = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(0.5 * np.pi * s_u)
        for tau_val in taus:
            tau = float(tau_val)
            if abs(tau) < 1e-6:
                gr = -(3.0 - d * d) / 144.0
                T = d / 3.0
                C = -d * (9.0 - d * d) / 405.0
                prox = 1.0
            else:
                r = solve_r0_scalar(tau, p)
                if p == 0.0:
                    rp = r
                    gr = (rp - 1.0 - tau - tau * tau / 6.0) / (tau**3)
                    T = float(
                        np.log(abs(tau) * np.sqrt(rp) / abs(rp - 1.0)) / np.log(rp)
                    )
                    prox = min(rp / 0.1, 1.0)
                else:
                    gr = ((r - p) / pq - tau - d / 6.0 * tau * tau) / (tau**3)
                    s = tau * float(np.sqrt(pq))
                    g = abs(s) * float(np.sqrt(r * (1.0 - r))) / abs(r - p)
                    L = float(np.log((r * q) / (p * (1.0 - r))))
                    T = float(np.log(g)) / L
                    prox = min(r / max(0.08 * p, 1e-6), (1.0 - r) / 0.05, 1.0)
                C = (
                    exact_C_scalar(tau, p)
                    if -1.0 <= tau <= min(2.5, hi - 0.15)
                    else float("nan")
                )
            pts_tau_l.append(tau)
            pts_d_l.append(d)
            pts_Gr_l.append(gr)
            pts_T_l.append(T)
            pts_C_l.append(C)
            pts_prox_l.append(prox)

    pts_tau = np.array(pts_tau_l, dtype=np.float64)
    pts_d = np.array(pts_d_l, dtype=np.float64)
    pts_Gr = np.array(pts_Gr_l, dtype=np.float64)
    pts_T = np.array(pts_T_l, dtype=np.float64)
    pts_C = np.array(pts_C_l, dtype=np.float64)
    pts_prox = np.array(pts_prox_l, dtype=np.float64)
    c_mask = ~np.isnan(pts_C)

    gt_list: list[NDArray[np.float64]] = []
    gd_list: list[NDArray[np.float64]] = []
    for d_val in np.linspace(0.0, 1.0, 25):
        d = float(d_val)
        ts = np.linspace(tau_lo_fn(d), tau_hi_fn(d), 41)
        gt_list.append(ts)
        gd_list.append(np.full_like(ts, d))
    gt = np.concatenate(gt_list)
    gd = np.concatenate(gd_list)

    # LeanC(Q3, Pr5, Pt5, Pc3; Q0=1) monomial basis
    q_terms = aniso_terms_capped(3, lambda a: 3 if a <= 1 else 2, 0, min_a=1)
    pr_terms = aniso_terms_capped(5, lambda a: 3 if a <= 3 else 2, 0, min_a=1)
    pt_terms = aniso_terms_capped(5, lambda a: 3 if a <= 3 else 2, 1, min_a=2)
    pc_terms = aniso_terms_capped(3, lambda a: 2, 1, min_a=1)

    Xq = build_mat(pts_tau, pts_d, q_terms)
    Xpr = build_mat(pts_tau, pts_d, pr_terms)
    Xpt = build_mat(pts_tau, pts_d, pt_terms)
    Xpc = build_mat(pts_tau, pts_d, pc_terms)
    Xq_glob = build_mat(gt, gd, q_terms)
    q_a1_idx = [(i, b) for i, (a, b) in enumerate(q_terms) if a == 1]

    nq, npr, npt = len(q_terms), len(pr_terms), len(pt_terms)
    dQ1_dcq = np.zeros((len(pts_d), nq), dtype=np.float64)
    for i, b in q_a1_idx:
        dQ1_dcq[:, i] = pts_d**b

    gr0_base = -(3.0 - pts_d**2) / 144.0
    T0_base = pts_d / 3.0
    T1_base = -(15.0 - 11.0 * pts_d**2) / 144.0
    C0_base = -pts_d * (9.0 - pts_d**2) / 405.0

    # Pole-free initialization
    cq0 = np.zeros(nq, dtype=np.float64)
    init_map = {
        (1, 1): 1.2,
        (2, 0): -0.15,
        (2, 2): 0.8,
        (3, 1): 0.15,
        (4, 0): 0.005,
        (4, 2): 0.01,
    }
    for i, t in enumerate(q_terms):
        if t in init_map:
            cq0[i] = init_map[t]
    alpha = 1.0
    while float((1.0 + Xq_glob @ (alpha * cq0)).min()) < 0.25:
        alpha *= 0.85
    cq0 = alpha * cq0

    Q_init = 1.0 + Xq @ cq0
    Q1_i = dQ1_dcq @ cq0
    cpr0, *_ = np.linalg.lstsq(Xpr, pts_Gr * Q_init - gr0_base, rcond=None)
    cpt0, *_ = np.linalg.lstsq(
        Xpt,
        pts_T * Q_init - T0_base - (T1_base + T0_base * Q1_i) * pts_tau,
        rcond=None,
    )

    tail_aware = np.where((pts_tau > -1.0) & (pts_tau < 3.6), 2.5, 1.0) * (
        0.3 + 0.7 * pts_prox
    )
    base_w_gr = (28.0 * np.abs(pts_tau) + 1.0) * tail_aware
    base_w_T = tail_aware

    def eval_s1(
        params: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        cq = params[:nq]
        cpr = params[nq : nq + npr]
        cpt = params[nq + npr :]
        Q = 1.0 + Xq @ cq
        Q1 = dQ1_dcq @ cq
        Pr = gr0_base + Xpr @ cpr
        Pt = T0_base + (T1_base + T0_base * Q1) * pts_tau + Xpt @ cpt
        return Pr, Pt, Q

    def make_rj(
        w_gr: NDArray[np.float64], w_T: NDArray[np.float64]
    ) -> tuple[
        Callable[[NDArray[np.float64]], NDArray[np.float64]],
        Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ]:
        def fun(params: NDArray[np.float64]) -> NDArray[np.float64]:
            Pr, Pt, Q = eval_s1(params)
            Q_glob = 1.0 + Xq_glob @ params[:nq]
            pen = np.where(Q_glob < 0.15, 300.0 * (0.15 - Q_glob), 0.0)
            return np.concatenate(
                [w_gr * (Pr / Q - pts_Gr), w_T * (Pt / Q - pts_T), pen]
            )

        def jac(params: NDArray[np.float64]) -> NDArray[np.float64]:
            Pr, Pt, Q = eval_s1(params)
            inv_q = 1.0 / Q
            inv_q2 = inv_q * inv_q
            Q_glob = 1.0 + Xq_glob @ params[:nq]
            n_pts = len(pts_tau)
            J = np.zeros((2 * n_pts + len(gt), nq + npr + npt), dtype=np.float64)
            J[:n_pts, :nq] = -w_gr[:, None] * (Pr * inv_q2)[:, None] * Xq
            J[:n_pts, nq : nq + npr] = (w_gr * inv_q)[:, None] * Xpr
            dPt_dcq = (T0_base * pts_tau)[:, None] * dQ1_dcq
            J[n_pts : 2 * n_pts, :nq] = w_T[:, None] * (
                dPt_dcq * inv_q[:, None] - (Pt * inv_q2)[:, None] * Xq
            )
            J[n_pts : 2 * n_pts, nq + npr :] = (w_T * inv_q)[:, None] * Xpt
            active = (Q_glob < 0.15).astype(np.float64)
            J[2 * n_pts :, :nq] = -300.0 * active[:, None] * Xq_glob
            return J

        return fun, jac

    # Stage 1: joint nonlinear least squares + 5 IRLS refinements
    p1 = np.concatenate([cq0, cpr0, cpt0])
    fun, jac = make_rj(base_w_gr, base_w_T)
    p1 = optimize.least_squares(fun, p1, jac=jac, method="trf", max_nfev=1500).x
    for _ in range(5):
        Pr, Pt, Q = eval_s1(p1)
        w_gr = base_w_gr * np.sqrt(np.abs(base_w_gr * (Pr / Q - pts_Gr)) + 1e-6)
        w_T = base_w_T * np.sqrt(np.abs(base_w_T * (Pt / Q - pts_T)) + 1e-6)
        fun, jac = make_rj(w_gr, w_T)
        p1 = optimize.least_squares(fun, p1, jac=jac, method="trf", max_nfev=1000).x

    cq = p1[:nq]
    cpr = p1[nq : nq + npr]
    cpt = p1[nq + npr :]

    # Stage 2: fit P_C / Q^2 with Q fixed via 4 IRLS weighted linear least squares steps
    Q_all = 1.0 + Xq @ cq
    X_c_eff = Xpc[c_mask] / (Q_all[c_mask] ** 2)[:, None]
    y_c_eff = pts_C[c_mask] - C0_base[c_mask] / (Q_all[c_mask] ** 2)
    w_c = np.ones(int(np.sum(c_mask)), dtype=np.float64)
    cpc = np.zeros(len(pc_terms), dtype=np.float64)
    for _ in range(4):
        sw = np.sqrt(w_c)
        cpc, *_ = np.linalg.lstsq(X_c_eff * sw[:, None], y_c_eff * sw, rcond=None)
        w_c = np.abs(X_c_eff @ cpc - y_c_eff) + 1e-5

    min_q = float((1.0 + Xq_glob @ cq).min())

    def to_by_a(
        terms: list[tuple[int, int]], coeffs: list[float]
    ) -> dict[int, dict[int, float]]:
        res: dict[int, dict[int, float]] = {}
        for (a, b), c in zip(terms, coeffs, strict=True):
            row = res.setdefault(a, {})
            row[b] = row.get(b, 0.0) + float(c)
        return res

    Q_by_a = to_by_a([(0, 0), *q_terms], [1.0, *cq.tolist()])
    Pr_by_a = to_by_a(pr_terms, cpr.tolist())
    Pr_by_a[0] = {0: -3.0 / 144.0, 2: 1.0 / 144.0}
    Pt_by_a = to_by_a(pt_terms, cpt.tolist())
    Pt_by_a[0] = {1: 1.0 / 3.0}
    q1 = Q_by_a.get(1, {})
    pt1: dict[int, float] = {0: -15.0 / 144.0, 2: 11.0 / 144.0}
    for b, c in q1.items():
        pt1[b + 1] = pt1.get(b + 1, 0.0) + (1.0 / 3.0) * c
    Pt_by_a[1] = pt1
    Pc_by_a = to_by_a(pc_terms, cpc.tolist())
    Pc_by_a[0] = {1: -9.0 / 405.0, 3: 1.0 / 405.0}

    return (
        pack_bivar_table(Q_by_a),
        pack_bivar_table(Pr_by_a),
        pack_bivar_table(Pt_by_a),
        pack_bivar_table(Pc_by_a),
        min_q,
    )


def format_bivar_table(
    name: str,
    table: BivarTable,
    exact_reprs: dict[tuple[int, int], str] | None = None,
) -> str:
    """Format a ``_BivarTable`` constant as paste-ready Python source."""
    exact_reprs = exact_reprs or {}
    lines = [f"{name}: _BivarTable = ("]
    for row_idx, (is_odd, cs) in enumerate(table):
        items = [
            exact_reprs.get((row_idx, col_idx), repr(c)) for col_idx, c in enumerate(cs)
        ]
        inner = f"({items[0]},)" if len(items) == 1 else f"({', '.join(items)})"
        lines.append(f"    ({is_odd}, {inner}),")
    lines.append(")")
    return "\n".join(lines)


def _eval_constant_expr(node: ast.AST) -> object:
    """Safely evaluate tuple/bool/numeric AST expressions (including simple fractions)."""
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


def load_tables_from_file(path: Path) -> dict[str, BivarTable]:
    """Parse ``_RAT_Q``, ``_RAT_PR``, ``_RAT_PT``, ``_RAT_PC`` from a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"_RAT_Q", "_RAT_PR", "_RAT_PT", "_RAT_PC"}
    found: dict[str, BivarTable] = {}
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


def max_table_diff(a: BivarTable, b: BivarTable) -> float:
    max_d = 0.0
    for (odd_a, cs_a), (odd_b, cs_b) in zip(a, b, strict=True):
        if odd_a != odd_b:
            return float("inf")
        for x, y in zip(cs_a, cs_b, strict=True):
            max_d = max(max_d, abs(x - y))
    return max_d


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare fitted tables against pypomp/random/binom.py (or --target-file).",
    )
    parser.add_argument(
        "--target-file",
        type=Path,
        default=None,
        help="Optional path to a binom.py file containing _RAT_* tables to verify against.",
    )
    args = parser.parse_args()

    rat_q, rat_pr, rat_pt, rat_pc, min_q = fit_binomial_rational()

    print(f"min Q(tau, d) on hugging domain: {min_q:.6f}")
    print()
    print(format_bivar_table("_RAT_Q", rat_q))
    print(
        format_bivar_table(
            "_RAT_PR",
            rat_pr,
            {(len(rat_pr) - 1, 0): "1.0 / 144.0", (len(rat_pr) - 1, 1): "-3.0 / 144.0"},
        )
    )
    print(
        format_bivar_table(
            "_RAT_PT",
            rat_pt,
            {
                (len(rat_pt) - 2, 2): "-15.0 / 144.0",
                (len(rat_pt) - 1, 0): "1.0 / 3.0",
            },
        )
    )
    print(
        format_bivar_table(
            "_RAT_PC",
            rat_pc,
            {(len(rat_pc) - 1, 0): "1.0 / 405.0", (len(rat_pc) - 1, 1): "-9.0 / 405.0"},
        )
    )

    if args.check:
        target_path = (
            args.target_file
            if args.target_file is not None
            else Path(__file__).resolve().parent.parent
            / "pypomp"
            / "random"
            / "binom.py"
        )
        ref = load_tables_from_file(target_path)
        if len(ref) != 4:
            print(
                f"\nSkipping check: {target_path} does not define _RAT_Q/_RAT_PR/_RAT_PT/_RAT_PC."
            )
            return 0

        diffs = {
            "_RAT_Q": max_table_diff(rat_q, ref["_RAT_Q"]),
            "_RAT_PR": max_table_diff(rat_pr, ref["_RAT_PR"]),
            "_RAT_PT": max_table_diff(rat_pt, ref["_RAT_PT"]),
            "_RAT_PC": max_table_diff(rat_pc, ref["_RAT_PC"]),
        }
        print()
        print(
            f"Check vs {target_path}: "
            + ", ".join(f"max|d{k[5:]}|={v:.3e}" for k, v in diffs.items())
        )
        if max(diffs.values()) > 1e-12:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

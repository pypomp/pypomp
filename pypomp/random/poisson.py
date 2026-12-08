"""
JAX implementation of the inverse Poisson CDF approximation and Poisson sampler.

Provides two methods based on Giles's (2016) asymptotic inverse Poisson CDF:
- ``"rational"`` (default): loop-free shared-denominator rational approximations
  to the root, O(1), and O(1/lam) terms paired with forward/survival PMF
  summation for small rates and small counts.
- ``"giles"``: direct port of CURAND ``poissinvf`` (central-region polynomials,
  Newton-Raphson fallback, and bottom-up/top-down summation).
"""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import dtypes

from ._branch import branching, jit, where_lazy
from ._dtype_helpers import _get_available_dtype, check_and_canonicalize_user_dtype
from ._ndtri import ndtri
from ._polyval import polyval

PoissonMethod = Literal["rational", "giles"]

_SQRT2 = float(np.sqrt(2.0))
_S_MIN = -1.3
_S_MAX = 6.0
_LAM_SPLIT = 4.0
_X_SMALL_THRESH = 10.0
_FWD_MAX_TERMS = 12
_BWD_MIN_LOOPS = 18

# Shared-denominator rational fits on s in [-1.3, 6.0] for Giles (2016):
#   g_r(s) = (r(s) - 1 - s - s^2/6) / s^3 = P_r(s) / Q(s)       (max |dr| = 2.8e-7)
#   T(s)   = log(|s| sqrt(r) / |r - 1|) / log(r) = P_T(s) / Q(s) (max |dT| = 6.7e-7)
#   C(s)   = O(1/lam) asymptotic term    = P_C(s) / Q(s)^2       (max |dC| = 1.9e-5 on [-1, 2.5])
# All roots of Q(s) lie strictly below -sqrt(2) (~ -1.47, -1.76, -2.80, -6.83).
_GILES_PR: tuple[float, ...] = (
    -8.391287393491785e-09,
    5.037774067721544e-07,
    -1.875987925298056e-05,
    -0.0014305455027279772,
    -0.009668702050439664,
    -0.02062995640839999,
    -0.013889352169443018,
)
_GILES_PT: tuple[float, ...] = (
    5.259093331471964e-07,
    -2.6016662790186256e-05,
    0.004223204425915499,
    0.06862834400753841,
    0.31583013285207967,
    0.5562237711216237,
    0.3333333160893555,
)
_GILES_PC: tuple[float, ...] = (
    -7.722638596728137e-05,
    -0.0012706571379486455,
    -0.008668981061338926,
    -0.02987001535962017,
    -0.05507007380640403,
    -0.05196975282856166,
    -0.019753595902635025,
)
_GILES_Q: tuple[float, ...] = (
    0.020218905385793785,
    0.25999616418772475,
    1.0675645587349705,
    1.7520049051435795,
    1.0,
)

# Giles (2016) / CURAND poissinvf central-region polynomial coefficients.
_RM_COEFFS: tuple[float, ...] = (
    2.82298751e-07,
    -2.58136133e-06,
    1.02118025e-05,
    -2.37996199e-05,
    4.05347462e-05,
    -6.63730967e-05,
    1.24762566e-04,
    -2.56970731e-04,
    5.58953132e-04,
    -1.33129194e-03,
    3.70367937e-03,
    -1.38888706e-02,
    1.66666667e-01,
)
_T_COEFFS: tuple[float, ...] = (
    1.86386867e-05,
    -2.07319499e-04,
    9.68945100e-04,
    -2.47340054e-03,
    3.79952985e-03,
    -3.86717047e-03,
    3.46960934e-03,
    -4.14125511e-03,
    5.86752093e-03,
    -8.38583787e-03,
    1.32793933e-02,
    -2.77755360e-02,
    3.33333333e-01,
)
_X_COEFFS: tuple[float, ...] = (
    -1.45852240e-04,
    1.46121529e-03,
    -6.10328845e-03,
    1.38117964e-02,
    -1.86988746e-02,
    1.68155118e-02,
    -1.33947970e-02,
    1.35698573e-02,
    -1.55377333e-02,
    1.74065334e-02,
    -1.98011178e-02,
)
_RM_COEFFS_ARR = np.array(_RM_COEFFS, dtype=np.float64)
_T_COEFFS_ARR = np.array(_T_COEFFS, dtype=np.float64)
_X_COEFFS_ARR = np.array(_X_COEFFS, dtype=np.float64)


# ---------------------------------------------------------------------------
# Rational method helpers
# ---------------------------------------------------------------------------


def _horner(coeffs: tuple[float, ...], x: jax.Array) -> jax.Array:
    """Evaluate a polynomial with Python scalar coefficients via Horner's rule."""
    acc = coeffs[0] * x + coeffs[1]
    for c in coeffs[2:]:
        acc = acc * x + c
    return acc


def _normal_quantile(u_safe: jax.Array, u_sym: jax.Array | None, dtype) -> jax.Array:
    """Standard normal quantile: fast ``erf_inv`` in float32, full ``ndtri`` in float64."""
    if dtypes.finfo(dtype).bits > 32:
        return ndtri(u_safe)
    if u_sym is None:
        u_sym = (u_safe - jnp.array(0.5, dtype=dtype)) * jnp.array(2.0, dtype=dtype)
    return jnp.array(_SQRT2, dtype=dtype) * lax.erf_inv(u_sym)


def _large_giles_rat(
    u_safe: jax.Array,
    u_sym: jax.Array | None,
    lam_safe: jax.Array,
    dtype,
) -> jax.Array:
    """Loop-free asymptotic Poisson quantile for ``lam > 4`` via Giles (2016)."""
    zero = jnp.array(0.0, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    z = _normal_quantile(u_safe, u_sym, dtype)
    inv_sqrt_lam = lax.rsqrt(lam_safe)
    sqrt_lam = lam_safe * inv_sqrt_lam
    inv_lam = inv_sqrt_lam * inv_sqrt_lam
    s = z * inv_sqrt_lam
    s_clip = jnp.clip(
        s, jnp.array(_S_MIN, dtype=dtype), jnp.array(_S_MAX, dtype=dtype)
    )
    inv_q = one / _horner(_GILES_Q, s_clip)
    gr = _horner(_GILES_PR, s_clip) * inv_q
    t_corr = _horner(_GILES_PT, s_clip) * inv_q
    c1 = _horner(_GILES_PC, s_clip) * (inv_q * inv_q) * inv_lam
    c_corr = c1 * (one - c1)
    z2 = z * z
    # Split integer part of lam out of floor() to preserve fractional precision at large lam.
    lam_int = jnp.floor(lam_safe)
    lam_frac = lam_safe - lam_int
    small_terms = z2 * (1.0 / 6.0) + z2 * s_clip * gr + t_corr + c_corr
    x_large = lam_int + jnp.floor(z * sqrt_lam + (lam_frac + small_terms))
    x_large = jnp.where(s <= jnp.array(-_SQRT2, dtype=dtype), zero, x_large)
    return jnp.maximum(x_large, zero)


def _small_pmf_cdf(
    u: jax.Array,
    q: jax.Array,
    lam_safe: jax.Array,
    dtype,
    max_inverse_cdf_loops: int,
) -> jax.Array:
    """Exact Poisson PMF summation for small rates and small counts.

    In float32, uses a backward survival sum against ``q = 1 - u`` when
    ``lam <= 4`` and ``u > 0.5`` (avoiding float32 rounding as the forward CDF
    approaches 1), and a forward CDF sum otherwise.
    """
    zero = jnp.array(0.0, dtype=dtype)
    half = jnp.array(0.5, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    use_dual = (
        max_inverse_cdf_loops >= _BWD_MIN_LOOPS and dtypes.finfo(dtype).bits <= 32
    )
    n_fwd = (
        min(_FWD_MAX_TERMS, max_inverse_cdf_loops)
        if use_dual
        else max_inverse_cdf_loops
    )

    if branching() and jnp.ndim(u) == 0:
        # Early-exit recursive conds for per-thread CuTe traces; bit-identical
        # to the unrolled loops below.
        def _fwd_scalar() -> jax.Array:
            pmf0 = lax.exp(-lam_safe)
            if n_fwd <= 1:
                return (pmf0 < u).astype(dtype)

            def search(k: int, pmf_k: jax.Array, cdf_k: jax.Array, cnt_k: jax.Array):
                if k == n_fwd:
                    return cnt_k + (cdf_k < u).astype(dtype)

                def next_step() -> jax.Array:
                    pmf_n = pmf_k * (lam_safe * (1.0 / k))
                    return search(k + 1, pmf_n, cdf_k + pmf_n, cnt_k + one)

                return lax.cond(cdf_k < u, next_step, lambda: cnt_k)

            return search(1, pmf0, pmf0, zero)

        if not use_dual:
            return _fwd_scalar()

        def _bwd_scalar() -> jax.Array:
            p = lax.exp(-lam_safe)
            pmfs = [p]
            for k in range(1, max_inverse_cdf_loops):
                p = p * (lam_safe * (1.0 / k))
                pmfs.append(p)

            def search_bwd(k: int, sf_k: jax.Array) -> jax.Array:
                sf_n = sf_k + pmfs[k]
                if k == 1:
                    return (sf_n > q).astype(dtype)
                return lax.cond(
                    sf_n > q,
                    lambda: jnp.array(float(k), dtype=dtype),
                    lambda: search_bwd(k - 1, sf_n),
                )

            return search_bwd(max_inverse_cdf_loops - 1, zero)

        use_bwd = (lam_safe <= jnp.array(_LAM_SPLIT, dtype=dtype)) & (u > half)
        return lax.cond(use_bwd, _bwd_scalar, _fwd_scalar)

    p = lax.exp(-lam_safe)
    pmfs = [p]
    for k in range(1, max_inverse_cdf_loops):
        p = p * (lam_safe * (1.0 / k))
        pmfs.append(p)

    cdf = pmfs[0]
    cnt_fwd = (cdf < u).astype(dtype)
    for k in range(1, n_fwd):
        cdf = cdf + pmfs[k]
        cnt_fwd = cnt_fwd + (cdf < u).astype(dtype)

    if not use_dual:
        return cnt_fwd

    sf = zero
    cnt_bwd = zero
    for k in range(max_inverse_cdf_loops - 1, 0, -1):
        sf = sf + pmfs[k]
        cnt_bwd = cnt_bwd + (sf > q).astype(dtype)

    use_bwd = (lam_safe <= jnp.array(_LAM_SPLIT, dtype=dtype)) & (u > half)
    return jnp.where(use_bwd, cnt_bwd, cnt_fwd)


def _poisson_core(
    u_f: jax.Array,
    q_f: jax.Array,
    u_safe: jax.Array,
    u_sym: jax.Array | None,
    lam_safe: jax.Array,
    float_dtype,
    max_inverse_cdf_loops: int,
) -> jax.Array:
    """Combine small-rate PMF summation and large-rate Giles rational quantile."""
    lam_split = jnp.array(_LAM_SPLIT, dtype=float_dtype)
    x_thresh = jnp.array(_X_SMALL_THRESH, dtype=float_dtype)

    if branching() and jnp.ndim(u_f) == 0:

        def _small() -> jax.Array:
            return _small_pmf_cdf(
                u_f, q_f, lam_safe, float_dtype, max_inverse_cdf_loops
            )

        def _large_or_small() -> jax.Array:
            xl = _large_giles_rat(u_safe, u_sym, lam_safe, float_dtype)
            return where_lazy(xl <= x_thresh, _small, lambda: xl)

        return where_lazy(lam_safe <= lam_split, _small, _large_or_small)

    xl = _large_giles_rat(u_safe, u_sym, lam_safe, float_dtype)
    xs = _small_pmf_cdf(u_f, q_f, lam_safe, float_dtype, max_inverse_cdf_loops)
    return jnp.where((lam_safe <= lam_split) | (xl <= x_thresh), xs, xl)


# ---------------------------------------------------------------------------
# Giles (2016) / CURAND poissinvf method helpers
# ---------------------------------------------------------------------------


def _central_region(s: jax.Array, lam: jax.Array, dtype) -> jax.Array:
    rm_coeffs = _RM_COEFFS_ARR.astype(dtype)
    t_coeffs = _T_COEFFS_ARR.astype(dtype)
    x_coeffs = _X_COEFFS_ARR.astype(dtype)

    rm = polyval(rm_coeffs, s)
    rm = s + s * (rm * s)

    t = polyval(t_coeffs, rm)
    x = polyval(x_coeffs, rm) / lam

    total = lam + (x + t) + lam * rm
    return jnp.floor(total)


def _newton_region(
    s: jax.Array, lam: jax.Array, dtype, max_newton_loops: int
) -> jax.Array:
    r = jnp.maximum(0.1, 1.0 + s)
    r_prev = r
    first = jnp.array(True, dtype=jnp.bool_)
    counter = 0

    for _ in range(max_newton_loops):
        diff = jnp.abs(r - r_prev)
        not_done = jnp.logical_or(first, diff > 1e-5)
        not_max_loops = counter < max_newton_loops
        keep_going = jnp.logical_and(not_done, not_max_loops)

        t = jnp.log(r)
        s2 = jnp.sqrt(2.0 * ((1.0 - r) + r * t))
        s2 = jnp.where(r < 1.0, -s2, s2)
        next_r = r - (s2 - s) * s2 / t
        next_r = jnp.maximum(next_r, 0.1 * r)

        r_new = jnp.where(keep_going, next_r, r)
        r_prev_new = jnp.where(keep_going, r, r_prev)
        first_new = jnp.array(False, dtype=jnp.bool_)
        counter_new = counter + 1

        r, r_prev, first, counter = r_new, r_prev_new, first_new, counter_new

    t = jnp.log(r)
    sqrt_term = jnp.sqrt(2.0 * r * ((1.0 - r) + r * t))
    log_correction = jnp.log(
        sqrt_term / jnp.maximum(jnp.abs(r - 1.0), jnp.finfo(dtype).tiny)
    )
    x = lam * r + log_correction / t
    x -= 0.0218 / (x + 0.065 * lam)
    return jnp.floor(x)


def _bottom_up(
    u: jax.Array, lam: jax.Array, dtype, max_inverse_cdf_loops: int
) -> jax.Array:
    lami = 1.0 / lam

    t0 = jnp.exp(0.5 * lam)
    del0 = jnp.where(u > 0.5, t0 * (1e-6 * t0), 0.0)
    s0 = 1.0 - t0 * (u * t0) + del0

    def _find_quantile(
        x_init: jax.Array, s0: jax.Array, del0: jax.Array, lami: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        zero = jnp.array(0.0, dtype=dtype)
        one = jnp.array(1.0, dtype=dtype)

        def step(x, s, delta):
            x_next = x + one
            t_next = x_next * lami
            return x_next, t_next * s + one, t_next * delta

        def search(i: int, x, s, delta):
            if i == max_inverse_cdf_loops:
                return x, s, delta
            return lax.cond(
                s < zero,
                lambda: search(i + 1, *step(x, s, delta)),
                lambda: (x, s, delta),
            )

        if branching():
            return search(0, x_init, s0, del0)

        x, s, delta = x_init, s0, del0
        for _ in range(max_inverse_cdf_loops):
            keep_going = s < zero
            x_next, s_next, delta_next = step(x, s, delta)
            x = lax.select(keep_going, x_next, x)
            s = lax.select(keep_going, s_next, s)
            delta = lax.select(keep_going, delta_next, delta)
        return x, s, delta

    x_init = jnp.array(0.0, dtype=dtype)
    x, s, delta = _find_quantile(x_init, s0, del0, lami)

    def _top_down_branch(state: tuple[jax.Array, jax.Array]) -> jax.Array:
        x_val, delta_val = state
        one = jnp.array(1.0, dtype=dtype)
        zero = jnp.array(0.0, dtype=dtype)

        delta_scaled = jnp.array(1e6, dtype=dtype) * delta_val
        t_thresh = jnp.array(1e7, dtype=dtype) * delta_scaled
        delta_scaled = (one - u) * delta_scaled

        x_hi = x_val
        delta_hi = delta_scaled
        for _ in range(max_inverse_cdf_loops):
            cond = delta_hi < t_thresh
            x_next = x_hi + one
            delta_next = delta_hi * (x_next * lami)
            x_hi = jnp.where(cond, x_next, x_hi)
            delta_hi = jnp.where(cond, delta_next, delta_hi)

        x_lo = x_hi
        s_lo = delta_hi
        t_lo = one
        for _ in range(max_inverse_cdf_loops):
            cond = s_lo > zero
            t_next = t_lo * (x_lo * lami)
            s_next = s_lo - t_next
            x_next = x_lo - one
            x_lo = jnp.where(cond, x_next, x_lo)
            s_lo = jnp.where(cond, s_next, s_lo)
            t_lo = jnp.where(cond, t_next, t_lo)
        return x_lo

    two = jnp.array(2.0, dtype=dtype)
    return lax.cond(
        s < two * delta,
        _top_down_branch,
        lambda state: state[0],
        operand=(x, delta),
    )


def _giles_poissoninv_scalar(
    u: jax.Array,
    lam: jax.Array,
    dtype,
    max_newton_loops: int = 5,
    max_inverse_cdf_loops: int = 20,
) -> jax.Array:
    u = jnp.asarray(u, dtype=dtype)
    lam = jnp.asarray(lam, dtype=dtype)

    zero = jnp.array(0.0, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    x0 = zero
    sqrt2 = jnp.sqrt(jnp.array(2.0, dtype=dtype))

    lam_invalid = lam <= zero
    lam_safe = jnp.where(lam_invalid, one, lam)

    def large_lambda_case(_: Any) -> jax.Array:
        s = ndtri(u) * lax.rsqrt(lam_safe)

        def central(_: Any) -> jax.Array:
            return _central_region(s, lam_safe, dtype)

        def non_central(_: Any) -> jax.Array:
            return lax.cond(
                s > -sqrt2,
                lambda __: _newton_region(s, lam_safe, dtype, max_newton_loops),
                lambda __: x0,
                operand=zero,
            )

        return lax.cond(
            jnp.logical_and(
                s > jnp.array(-0.6833501, dtype=dtype),
                s < jnp.array(1.777993, dtype=dtype),
            ),
            central,
            non_central,
            operand=zero,
        )

    large_lambda = lam_safe > jnp.array(4.0, dtype=dtype)
    x_large: jax.Array = lax.cond(
        large_lambda,
        large_lambda_case,
        lambda _: x0,
        operand=zero,
    )

    def bottom_up_branch(_: Any) -> jax.Array:
        return _bottom_up(u, lam_safe, dtype, max_inverse_cdf_loops)

    bottom_up = x_large <= jnp.array(10.0, dtype=dtype)
    x: jax.Array = lax.cond(
        bottom_up,
        bottom_up_branch,
        lambda _: x_large,
        operand=zero,
    )

    nan = jnp.array(jnp.nan, dtype=dtype)
    inf = jnp.array(jnp.inf, dtype=dtype)

    x = jnp.where(u < zero, nan, x)
    x = jnp.where(u == zero, zero, x)
    x = jnp.where(u == one, inf, x)
    x = jnp.where(u > one, nan, x)
    x = jnp.where(lam_invalid, nan, x)
    x = jnp.where(x < zero, zero, x)
    return x


_giles_poissoninv_vmap = jax.vmap(
    _giles_poissoninv_scalar, in_axes=(0, 0, None, None, None)
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@jit(static_argnames=["dtype", "max_newton_loops", "max_inverse_cdf_loops", "method"])
def fast_poisson(
    key: jax.Array,
    lam: jax.Array,
    dtype: np.dtype | None = None,
    max_newton_loops: int = 5,
    max_inverse_cdf_loops: int = 20,
    method: PoissonMethod = "rational",
) -> jax.Array:
    """Sample Poisson random variates using a GPU-optimized inverse CDF algorithm.

    Generates Poisson-distributed integers with rate ``lam`` using an
    approximate inverse CDF method based on Giles (2016) [1]_.  With
    ``method="rational"`` (default), evaluates Giles's asymptotic expansion via
    loop-free shared-denominator rational approximations paired with exact
    forward/survival PMF summation for small rates and counts.  With
    ``method="giles"``, uses the piecewise central-polynomial / Newton-Raphson
    / bottom-up-top-down algorithm from CURAND ``poissinvf``.  The output is
    very close to exact Poisson but not guaranteed to be identical to a
    reference sampler.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    lam : jax.Array
        Rate parameter(s).  Broadcast with ``key`` shape.  Negative values
        produce ``-1``.
    dtype : np.dtype or None, optional
        Integer output dtype.  Defaults to ``int64`` if
        ``jax_enable_x64=True``, otherwise ``int32``.
    max_newton_loops : int, optional
        Maximum Newton-Raphson iterations when ``method="giles"``.  Ignored for
        ``method="rational"``.  Defaults to ``5``.
    max_inverse_cdf_loops : int, optional
        Number of PMF summation terms for small counts.  Defaults to ``20``.
    method : {'rational', 'giles'}, optional
        Inverse CDF algorithm to use.  ``'rational'`` (default) is faster on
        GPU and avoids float32 ULP drift at large ``lam``; ``'giles'`` uses
        CURAND ``poissinvf``.

    Returns
    -------
    jax.Array
        Integer array of Poisson samples with the broadcast shape of
        ``lam``.  Returns ``-1`` for invalid (negative) rate inputs.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    Examples
    --------
    >>> import jax
    >>> from pypomp.random import fast_poisson
    >>> import jax.numpy as jnp
    >>> fast_poisson(jax.random.key(0), lam=5.0)
    Array(..., dtype=int32)
    >>> draws = fast_poisson(jax.random.key(0), lam=jnp.full(100_000, 5.0))
    >>> round(float(draws.mean()), 1)
    5.0

    References
    ----------
    .. [1] Giles, Michael B. "Algorithm 955: Approximation of the Inverse
       Poisson Cumulative Distribution Function." *ACM Transactions on
       Mathematical Software* 42, no. 1 (2016): 1–22.
       https://doi.org/10.1145/2699466.
    """
    if method not in ("rational", "giles"):
        raise ValueError(
            f"method argument to `fast_poisson` must be 'rational' or 'giles', "
            f"got {method!r}"
        )

    dtype = check_and_canonicalize_user_dtype(int if dtype is None else dtype)
    assert dtype is not None
    if not dtypes.issubdtype(dtype, np.integer):
        raise ValueError(
            f"dtype argument to `fast_poisson` must be an integer dtype, got {dtype}"
        )

    dtype = _get_available_dtype(dtype)
    assert dtype is not None

    if dtypes.issubdtype(dtype, np.int64):
        float_dtype = jnp.float64
    else:
        float_dtype = jnp.float32

    float_dtype = _get_available_dtype(float_dtype)
    assert float_dtype is not None

    lam_arr = jnp.asarray(lam)
    lam_float = lam_arr.astype(float_dtype)
    invalid = lam_float < 0.0
    is_zero = lam_float == 0.0
    lam_pos = jnp.where(
        invalid | is_zero, jnp.array(1.0, dtype=float_dtype), lam_float
    )

    if method == "giles":
        u_max = jnp.nextafter(
            jnp.array(1.0, dtype=float_dtype), jnp.array(0.0, dtype=float_dtype)
        )
        u = jnp.minimum(
            jax.random.uniform(key, lam_arr.shape, dtype=float_dtype), u_max
        )
        x = poissoninv(
            u,
            lam_pos,
            dtype=float_dtype,
            max_newton_loops=max_newton_loops,
            max_inverse_cdf_loops=max_inverse_cdf_loops,
            method="giles",
        )
        max_val = lam_pos + jnp.array(10.0, dtype=float_dtype) * jnp.sqrt(
            jnp.maximum(lam_pos, jnp.array(1.0, dtype=float_dtype))
        )
        x = jnp.minimum(x, max_val)
    elif dtypes.finfo(float_dtype).bits > 32:
        half_eps = jnp.array(0.5, dtype=float_dtype) * jnp.finfo(float_dtype).eps
        u_max = jnp.nextafter(
            jnp.array(1.0, dtype=float_dtype), jnp.array(0.0, dtype=float_dtype)
        )
        u = jnp.minimum(
            jax.random.uniform(key, lam_arr.shape, dtype=float_dtype) + half_eps,
            u_max,
        )
        q = jnp.array(1.0, dtype=float_dtype) - u
        x = _poisson_core(
            u, q, u, None, lam_pos, float_dtype, max_inverse_cdf_loops
        )
    else:
        # Draw symmetric u_sym in (-1, 1) directly so erf_inv avoids 2*u - 1
        # cancellation and u = 0.5 + 0.5*u_sym, q = 0.5 - 0.5*u_sym are centered.
        lo = np.nextafter(
            np.array(-1.0, dtype=float_dtype), np.array(0.0, dtype=float_dtype)
        )
        u_sym = jax.random.uniform(
            key, lam_arr.shape, dtype=float_dtype, minval=lo, maxval=1.0
        )
        half = jnp.array(0.5, dtype=float_dtype)
        u = half + half * u_sym
        q = half - half * u_sym
        x = _poisson_core(
            u, q, u, u_sym, lam_pos, float_dtype, max_inverse_cdf_loops
        )

    x_int = jnp.where(is_zero, jnp.array(0, dtype=dtype), x.astype(dtype))
    return jnp.where(invalid, jnp.array(-1, dtype=dtype), x_int)


@jit(static_argnames=["dtype", "max_newton_loops", "max_inverse_cdf_loops", "method"])
def poissoninv(
    u: jax.Array,
    lam: jax.Array,
    dtype: np.dtype | None = None,
    max_newton_loops: int = 5,
    max_inverse_cdf_loops: int = 20,
    method: PoissonMethod = "rational",
) -> jax.Array:
    """Compute the approximate inverse Poisson CDF using JAX primitives.

    Vectorised implementation based on Giles (2016) [1]_.  With
    ``method="rational"`` (default), uses a loop-free shared-denominator
    rational approximation for the asymptotic region and forward/survival PMF
    summation for small rates and counts.  With ``method="giles"``, uses the
    piecewise central-polynomial / Newton-Raphson / bottom-up-top-down
    algorithm from CURAND ``poissinvf``.

    Parameters
    ----------
    u : jax.Array
        Uniform probabilities in ``[0, 1]``.  Scalar or array.
    lam : jax.Array
        Poisson rate parameter(s).  Must be positive.  Broadcast-
        compatible with ``u``.
    dtype : np.dtype or None, optional
        Floating-point or integer dtype for the return value.  Inferred from
        inputs if ``None``.
    max_newton_loops : int, optional
        Maximum Newton-Raphson iterations when ``method="giles"``.  Ignored for
        ``method="rational"``.  Defaults to ``5``.
    max_inverse_cdf_loops : int, optional
        Number of PMF summation terms for small counts.  Defaults to ``20``.
    method : {'rational', 'giles'}, optional
        Inverse CDF algorithm to use.  ``'rational'`` (default) or ``'giles'``.

    Returns
    -------
    jax.Array
        Array of Poisson quantiles with the broadcast shape of ``u`` and
        ``lam``.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    See Also
    --------
    fast_poisson : High-level sampler that wraps this function.

    References
    ----------
    .. [1] Giles, Michael B. "Algorithm 955: Approximation of the Inverse
       Poisson Cumulative Distribution Function." *ACM Transactions on
       Mathematical Software* 42, no. 1 (2016): 1–22.
       https://doi.org/10.1145/2699466.
    """
    if method not in ("rational", "giles"):
        raise ValueError(
            f"method argument to `poissoninv` must be 'rational' or 'giles', "
            f"got {method!r}"
        )

    u_arr, lam_arr = jnp.broadcast_arrays(u, lam)
    if branching() and u_arr.ndim and u_arr.size == 1 and method == "rational":
        res = poissoninv(
            u_arr.reshape(()),
            lam_arr.reshape(()),
            dtype=dtype,
            max_newton_loops=max_newton_loops,
            max_inverse_cdf_loops=max_inverse_cdf_loops,
            method=method,
        )
        return res.reshape(u_arr.shape)

    if dtype is None:
        dtype = jnp.result_type(u_arr, lam_arr)
        if not dtypes.issubdtype(dtype, np.floating):
            dtype = jnp.dtype(jnp.float32)

    dtype = check_and_canonicalize_user_dtype(dtype)
    assert dtype is not None
    if not (
        dtypes.issubdtype(dtype, np.floating) or dtypes.issubdtype(dtype, np.integer)
    ):
        raise ValueError(
            f"dtype argument to `poissoninv` must be a float or integer dtype, "
            f"got {dtype}"
        )

    if dtypes.issubdtype(dtype, np.integer):
        if dtypes.issubdtype(dtype, np.int64):
            float_dtype = jnp.float64
        else:
            float_dtype = jnp.float32
    else:
        float_dtype = dtype

    float_dtype = _get_available_dtype(float_dtype)
    assert float_dtype is not None

    if method == "giles":
        if u_arr.size == 1:
            res = _giles_poissoninv_scalar(
                u_arr.reshape(()),
                lam_arr.reshape(()),
                float_dtype,
                max_newton_loops,
                max_inverse_cdf_loops,
            ).reshape(u_arr.shape)
        else:
            flat_u = u_arr.reshape(-1)
            flat_lam = lam_arr.reshape(-1)
            flat_res = _giles_poissoninv_vmap(
                flat_u, flat_lam, float_dtype, max_newton_loops, max_inverse_cdf_loops
            )
            res = flat_res.reshape(u_arr.shape)
    else:
        u_f = jnp.asarray(u_arr, dtype=float_dtype)
        lam_f = jnp.asarray(lam_arr, dtype=float_dtype)

        zero = jnp.array(0.0, dtype=float_dtype)
        half = jnp.array(0.5, dtype=float_dtype)
        one = jnp.array(1.0, dtype=float_dtype)

        lam_invalid = lam_f <= zero
        lam_safe = jnp.where(lam_invalid, one, lam_f)
        # Keep normal-quantile inputs strictly inside (0, 1) so boundary u in {0, 1}
        # never produces inf - inf intermediates; boundary outputs are assigned below.
        u_safe = jnp.where((u_f > zero) & (u_f < one), u_f, half)
        q_f = one - u_f

        res = _poisson_core(
            u_f, q_f, u_safe, None, lam_safe, float_dtype, max_inverse_cdf_loops
        )

        nan = jnp.array(jnp.nan, dtype=float_dtype)
        inf = jnp.array(jnp.inf, dtype=float_dtype)

        res = jnp.where((u_f >= zero) & (u_f <= one), res, nan)
        res = jnp.where(u_f == zero, zero, res)
        res = jnp.where(u_f == one, inf, res)
        res = jnp.where(lam_invalid, nan, res)
        res = jnp.where(res < zero, zero, res)

    if dtypes.issubdtype(dtype, np.integer):
        res = jnp.where(jnp.isnan(res) | jnp.isinf(res), -1.0, res)
        return res.astype(dtype)
    return res.astype(dtype)

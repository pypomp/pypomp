"""
JAX implementation of the inverse Binomial CDF approximation and Binomial sampler.

Provides two methods:
- ``"rational"`` (default): loop-free shared-denominator bivariate rational
  approximation to Temme's (1992) uniform incomplete-beta inversion paired with
  exact forward/survival PMF summation for small counts.
- ``"normal"``: normal asymptotic expansion formulas Q_N0, Q_N1, Q_N2 from
  Giles and Beentjes (2024) with bottom-up exact inverse CDF summation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import dtypes

from ._branch import branching, jit, where_lazy
from ._dtype_helpers import (
    _get_available_dtype,
    check_and_canonicalize_user_dtype,
)
from ._ndtri import ndtri

BinomialMethod = Literal["rational", "normal"]

_SQRT2 = float(np.sqrt(2.0))
_FWD_MAX_TERMS = 10
_BWD_MIN_LOOPS = 10
_NP_BWD_MAX = 0.8

# Parity-constrained bivariate rational fits on tau in [-2.10 + 0.80*d,
# 2.20 + 2.20*d + 0.60*d^2] and d = 1 - 2p in [0, 1] for Temme's (1992) uniform
# incomplete-beta inversion (N = n + 1, tau = z / sqrt(N*p*q)):
#   r0(tau, d) = p + p*q * (tau + d/6*tau^2 + tau^3 * P_r(tau, d) / Q(tau, d))
#   T(tau, d)  = P_T(tau, d) / Q(tau, d)
#   C(tau, d)  = P_C(tau, d) / Q(tau, d)^2
# Leading tau -> 0 asymptotics are exact and Q(tau, d) >= 0.311 on the domain.
# Each entry corresponds to a descending power of tau: (is_odd_d, coeffs_in_d2).
_BivarTable = tuple[tuple[bool, tuple[float, ...]], ...]

_RAT_Q: _BivarTable = (
    (True, (0.008802477641318978,)),
    (False, (0.013553312391905036, -0.10566803611337458)),
    (True, (-0.0072568744834877515, 0.39806534032878216)),
    (False, (1.0,)),
)
_RAT_PR: _BivarTable = (
    (True, (-6.379157283580389e-06,)),
    (False, (6.750353199368888e-05, 1.7721308427044045e-05)),
    (True, (-7.081173148643778e-05, -0.0004108777366105519)),
    (False, (-0.00016087185390645015, 0.0016571100547190555)),
    (True, (0.002570900416040816, -0.004246831893500181)),
    (False, (1.0 / 144.0, -3.0 / 144.0)),
)
_RAT_PT: _BivarTable = (
    (False, (0.00010646742271588982, -5.851093147584517e-05)),
    (True, (-0.0005526399624187482,)),
    (False, (-0.0029599510206733183, 0.008075764040378899)),
    (True, (0.03529891745543423, -0.06811494030328438)),
    (False, (-0.002418958161162584, 0.2090773356651496, -15.0 / 144.0)),
    (True, (1.0 / 3.0,)),
)
_RAT_PC: _BivarTable = (
    (False, (0.0006109004373655735, 0.0007898925232771349)),
    (True, (-0.0014874642944706655,)),
    (False, (-0.002951919619843405, 0.001979923363819725)),
    (True, (1.0 / 405.0, -9.0 / 405.0)),
)


# ---------------------------------------------------------------------------
# Rational method helpers
# ---------------------------------------------------------------------------


def _eval_bivar(
    table: _BivarTable, tau: jax.Array, d: jax.Array, d2: jax.Array
) -> jax.Array:
    """Evaluate a parity-constrained bivariate polynomial via nested Horner."""

    def _eval_d(is_odd: bool, cs: tuple[float, ...]) -> jax.Array | float:
        v: jax.Array | float = cs[0]
        for c in cs[1:]:
            v = v * d2 + c
        return v * d if is_odd else v

    acc = _eval_d(*table[0])
    for is_odd, cs in table[1:]:
        acc = acc * tau + _eval_d(is_odd, cs)
    return jnp.asarray(acc, dtype=tau.dtype)


def _normal_quantile(u_safe: jax.Array, u_sym: jax.Array | None, dtype) -> jax.Array:
    """Standard normal quantile: fast ``erf_inv`` in float32, full ``ndtri`` in float64."""
    if dtypes.finfo(dtype).bits > 32:
        return ndtri(u_safe)
    if u_sym is None:
        u_sym = (u_safe - jnp.array(0.5, dtype=dtype)) * jnp.array(2.0, dtype=dtype)
    return jnp.array(_SQRT2, dtype=dtype) * lax.erf_inv(u_sym)


def _np_split(n_s: jax.Array, p_s: jax.Array, dtype) -> tuple[jax.Array, jax.Array]:
    """Split ``n_s * p_s`` into ``(np_int, np_frac)`` with full fractional precision.

    In float32, splits both operands into 12-bit halves so large ``n_s`` does
    not lose fractional bits before ``floor()``.
    """
    if dtypes.finfo(dtype).bits > 32:
        np_ = n_s * p_s
        np_int = jnp.floor(np_)
        return np_int, np_ - np_int
    mask = np.uint32(0xFFFFF000)
    n_hi = lax.bitcast_convert_type(
        lax.bitcast_convert_type(n_s, np.uint32) & mask, np.float32
    )
    n_lo = n_s - n_hi
    p_hi = lax.bitcast_convert_type(
        lax.bitcast_convert_type(p_s, np.uint32) & mask, np.float32
    )
    p_lo = p_s - p_hi
    prod_hi = n_hi * p_hi
    prod_lo = n_hi * p_lo + n_lo * p_hi + n_lo * p_lo
    np_int0 = jnp.floor(prod_hi)
    np_frac0 = (prod_hi - np_int0) + prod_lo
    carry = jnp.floor(np_frac0)
    return np_int0 + carry, np_frac0 - carry


def _large_binomial_rat(
    u_safe: jax.Array,
    u_sym: jax.Array | None,
    n_s: jax.Array,
    p_s: jax.Array,
    log_q: jax.Array,
    dtype,
) -> jax.Array:
    """Loop-free uniform asymptotic Binomial quantile for ``p_s <= 0.5``."""
    zero = jnp.array(0.0, dtype=dtype)
    half = jnp.array(0.5, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    tiny = jnp.array(jnp.finfo(dtype).tiny, dtype=dtype)

    z = _normal_quantile(u_safe, u_sym, dtype)
    N = n_s + one
    q_p = one - p_s
    pq = p_s * q_p
    d = q_p - p_s
    d2 = d * d
    Npq = jnp.maximum(N * pq, tiny)
    inv_s = lax.rsqrt(Npq)
    sqrt_Npq = Npq * inv_s
    inv_Npq = inv_s * inv_s
    tau = z * inv_s

    t_lo = jnp.array(-2.10, dtype=dtype) + jnp.array(0.80, dtype=dtype) * d
    t_hi = (
        jnp.array(2.20, dtype=dtype)
        + (jnp.array(2.20, dtype=dtype) + jnp.array(0.60, dtype=dtype) * d) * d
    )
    tc = jnp.clip(tau, t_lo, t_hi)

    inv_q = one / _eval_bivar(_RAT_Q, tc, d, d2)
    gr = _eval_bivar(_RAT_PR, tc, d, d2) * inv_q
    t_corr = _eval_bivar(_RAT_PT, tc, d, d2) * inv_q
    c1 = _eval_bivar(_RAT_PC, tc, d, d2) * (inv_q * inv_q) * inv_Npq
    c_corr = c1 * (one - c1)

    z2 = z * z
    np_int, np_frac = _np_split(n_s, p_s, dtype)
    small_terms = (d * (1.0 / 6.0)) * z2 + z2 * tc * gr + t_corr + c_corr
    xl = np_int + jnp.floor(z * sqrt_Npq + (np_frac + p_s + small_terms))

    # Exact KL boundary conditions guarantee 0 at the lower boundary and n at the upper.
    xl = jnp.where((z < zero) & (half * z2 >= -N * log_q), zero, xl)
    xl = jnp.where(
        (z > zero) & (half * z2 >= -N * jnp.log(jnp.maximum(p_s, tiny))), n_s, xl
    )
    return jnp.clip(xl, zero, n_s)


def _small_pmf_cdf(
    u_s: jax.Array,
    q_s: jax.Array,
    n_s: jax.Array,
    p_s: jax.Array,
    log_q: jax.Array,
    dtype,
    exact_max: int,
) -> jax.Array:
    """Exact Binomial PMF summation for small counts (``p_s <= 0.5``).

    In float32 with ``exact_max >= 10``, uses a backward survival sum against
    ``q_s = 1 - u_s`` when ``n_s * p_s <= 0.8`` and ``u_s > 0.5`` to avoid
    float32 rounding as the forward CDF approaches 1.
    """
    zero = jnp.array(0.0, dtype=dtype)
    half = jnp.array(0.5, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    tiny = jnp.array(jnp.finfo(dtype).tiny, dtype=dtype)
    q_p = jnp.maximum(one - p_s, tiny)
    ratio = p_s / q_p

    use_dual = exact_max >= _BWD_MIN_LOOPS and dtypes.finfo(dtype).bits <= 32
    n_fwd = min(_FWD_MAX_TERMS, exact_max) if use_dual else exact_max

    if branching() and jnp.ndim(u_s) == 0:
        # Early-exit recursive conds for per-thread CuTe traces; bit-identical
        # to the unrolled loops below.
        def _fwd_scalar() -> jax.Array:
            pmf0 = lax.exp(n_s * log_q)
            if n_fwd <= 1:
                return jnp.minimum((pmf0 < u_s).astype(dtype), n_s)

            def search(k: int, pmf_k: jax.Array, cdf_k: jax.Array, cnt_k: jax.Array):
                if k == n_fwd:
                    return jnp.minimum(cnt_k + (cdf_k < u_s).astype(dtype), n_s)

                def next_step() -> jax.Array:
                    num = jnp.maximum(n_s - jnp.array(float(k - 1), dtype=dtype), zero)
                    pmf_n = pmf_k * (num * jnp.array(1.0 / k, dtype=dtype)) * ratio
                    return search(k + 1, pmf_n, cdf_k + pmf_n, cnt_k + one)

                return lax.cond(cdf_k < u_s, next_step, lambda: jnp.minimum(cnt_k, n_s))

            return search(1, pmf0, pmf0, zero)

        if not use_dual:
            return _fwd_scalar()

        def _bwd_scalar() -> jax.Array:
            pmf = lax.exp(n_s * log_q)
            pmfs = [pmf]
            for k in range(1, exact_max):
                num = jnp.maximum(n_s - jnp.array(float(k - 1), dtype=dtype), zero)
                pmf = pmf * (num * jnp.array(1.0 / k, dtype=dtype)) * ratio
                pmfs.append(pmf)

            def search_bwd(k: int, sf_k: jax.Array) -> jax.Array:
                sf_n = sf_k + pmfs[k]
                if k == 1:
                    return (sf_n > q_s).astype(dtype)
                return lax.cond(
                    sf_n > q_s,
                    lambda: jnp.array(float(k), dtype=dtype),
                    lambda: search_bwd(k - 1, sf_n),
                )

            return search_bwd(exact_max - 1, zero)

        use_bwd = (n_s * p_s <= jnp.array(_NP_BWD_MAX, dtype=dtype)) & (u_s > half)
        return lax.cond(use_bwd, _bwd_scalar, _fwd_scalar)

    pmf = lax.exp(n_s * log_q)
    pmfs = [pmf]
    for k in range(1, exact_max):
        num = jnp.maximum(n_s - jnp.array(float(k - 1), dtype=dtype), zero)
        pmf = pmf * (num * jnp.array(1.0 / k, dtype=dtype)) * ratio
        pmfs.append(pmf)

    cdf = pmfs[0]
    cnt_fwd = (cdf < u_s).astype(dtype)
    for k in range(1, n_fwd):
        cdf = cdf + pmfs[k]
        cnt_fwd = cnt_fwd + (cdf < u_s).astype(dtype)
    cnt_fwd = jnp.minimum(cnt_fwd, n_s)

    if not use_dual:
        return cnt_fwd

    sf = zero
    cnt_bwd = zero
    for k in range(exact_max - 1, 0, -1):
        sf = sf + pmfs[k]
        cnt_bwd = cnt_bwd + (sf > q_s).astype(dtype)

    use_bwd = (n_s * p_s <= jnp.array(_NP_BWD_MAX, dtype=dtype)) & (u_s > half)
    return jnp.where(use_bwd, cnt_bwd, cnt_fwd)


def _binomial_rational_core(
    u_s: jax.Array,
    q_s: jax.Array,
    u_safe: jax.Array,
    u_sym_s: jax.Array | None,
    n_s: jax.Array,
    p_s: jax.Array,
    dtype,
    exact_max: int,
) -> jax.Array:
    """Combine small-count exact PMF summation and bivariate rational Temme quantile."""
    log_q = jnp.log1p(-p_s)
    if exact_max <= 0:
        return _large_binomial_rat(u_safe, u_sym_s, n_s, p_s, log_q, dtype)

    use_dual = exact_max >= _BWD_MIN_LOOPS and dtypes.finfo(dtype).bits <= 32
    x_thresh = jnp.array(float(min(_FWD_MAX_TERMS, exact_max)), dtype=dtype)
    np_bwd_max = jnp.array(_NP_BWD_MAX, dtype=dtype)

    if branching() and jnp.ndim(u_s) == 0:

        def _small() -> jax.Array:
            return _small_pmf_cdf(u_s, q_s, n_s, p_s, log_q, dtype, exact_max)

        def _large_or_small() -> jax.Array:
            xl = _large_binomial_rat(u_safe, u_sym_s, n_s, p_s, log_q, dtype)
            return where_lazy(xl < x_thresh, _small, lambda: xl)

        if use_dual:
            return where_lazy(n_s * p_s <= np_bwd_max, _small, _large_or_small)
        return _large_or_small()

    xl = _large_binomial_rat(u_safe, u_sym_s, n_s, p_s, log_q, dtype)
    xs = _small_pmf_cdf(u_s, q_s, n_s, p_s, log_q, dtype, exact_max)
    use_small = (
        (xl < x_thresh) | (n_s * p_s <= np_bwd_max) if use_dual else xl < x_thresh
    )
    return jnp.where(use_small, xs, xl)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@jit(static_argnames=["order", "exact_max", "dtype", "method"])
def fast_multinomial(
    key: jax.Array,
    n: jax.Array,
    p: jax.Array,
    order: int = 2,
    exact_max: int = 10,
    dtype: np.dtype | None = None,
    method: BinomialMethod = "rational",
) -> jax.Array:
    """Sample multinomial random variates using a GPU-optimized inverse CDF algorithm.

    Generates multinomial counts by sequentially sampling binomial components
    via :func:`fast_binomial`.  Results are very close to exact but not
    guaranteed to be identical to a reference sampler.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    n : jax.Array
        Number of trials.  Shape ``(...,)``.
    p : jax.Array
        Category probabilities.  Shape ``(..., k)`` where ``k`` is the
        number of categories.  Probabilities along the last axis are
        normalised automatically.
    order : int, optional
        Order of the normal asymptotic expansion (0, 1, or 2) when
        ``method="normal"``.  Ignored for ``method="rational"``.  Defaults
        to ``2``.
    exact_max : int, optional
        Number of terms in the exact PMF summation for small counts.
        Defaults to ``10``.
    dtype : np.dtype or None, optional
        Output dtype (float or integer).  Defaults to ``float64`` if
        ``jax_enable_x64=True``, otherwise ``float32``.  Integer dtypes
        return ``-1`` for invalid inputs.
    method : {'rational', 'normal'}, optional
        Inverse CDF algorithm to use.  ``'rational'`` (default) uses a
        bivariate rational approximation to Temme's (1992) [2]_ inversion;
        ``'normal'`` uses the Giles and Beentjes (2024) [1]_ normal expansion.

    Returns
    -------
    jax.Array
        Multinomial count array with the same shape as ``p`` and the
        specified ``dtype``.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    References
    ----------
    .. [1] Giles, Michael B., and Casper Beentjes. "Approximation of an
       Inverse of the Incomplete Beta Function." In *Mathematical Software
       – ICMS 2024*, vol. 14749. Springer, 2024.
       https://doi.org/10.1007/978-3-031-64529-7_22.
    .. [2] Temme, N. M. "Asymptotic Inversion of the Incomplete Beta
       Function." *Journal of Computational and Applied Mathematics* 41,
       no. 1–2 (1992): 145–57. https://doi.org/10.1016/0377-0427(92)90244-R.
    """
    if method not in ("rational", "normal"):
        raise ValueError(
            f"method argument to `fast_multinomial` must be 'rational' or 'normal', "
            f"got {method!r}"
        )

    dtype = check_and_canonicalize_user_dtype(float if dtype is None else dtype)
    if not (
        dtypes.issubdtype(dtype, np.floating) or dtypes.issubdtype(dtype, np.integer)
    ):
        raise ValueError(
            f"dtype argument to `fast_multinomial` must be a float or integer dtype, got {dtype}"
        )
    n = jnp.asarray(n)
    p = jnp.asarray(p)
    if p.ndim < 1:
        raise ValueError("p must have at least 1 dimension (categories)")

    p_shape = p.shape
    shape_batch = p_shape[:-1]
    num_cat = int(p_shape[-1])

    n_broadcast = jnp.broadcast_to(n, shape_batch)

    p_sum = jnp.sum(p, axis=-1, keepdims=True)
    p_safe_sum = jnp.where(p_sum == 0, 1.0, p_sum)
    p = p / p_safe_sum

    keys = jax.random.split(key, num_cat - 1)
    n_remaining = n_broadcast
    p_remain = jnp.ones(shape_batch, dtype=p.dtype)
    out = []

    for j in range(num_cat - 1):
        p_remain_safe = jnp.where(p_remain > 0.0, p_remain, 1.0)
        p_cur = p[..., j] / p_remain_safe
        p_cur = jnp.clip(p_cur, 0.0, 1.0)
        x = fast_binomial(
            keys[j],
            n_remaining,
            p_cur,
            order=order,
            exact_max=exact_max,
            dtype=dtype,
            method=method,
        )
        out.append(x)
        n_remaining = n_remaining - x
        p_remain = p_remain - p[..., j]
    out.append(n_remaining)

    return jnp.stack(out, axis=-1).astype(dtype)


@jit(static_argnames=["order", "exact_max", "dtype", "method"])
def fast_binomial(
    key: jax.Array,
    n: jax.Array,
    p: jax.Array,
    order: int = 2,
    exact_max: int = 10,
    dtype: np.dtype | None = None,
    method: BinomialMethod = "rational",
) -> jax.Array:
    """Sample binomial random variates using a GPU-optimized inverse CDF algorithm.

    Generates binomial counts with parameters ``(n, p)`` using an approximate
    inverse CDF algorithm.  With ``method="rational"`` (default), evaluates a
    loop-free bivariate rational approximation to Temme's (1992) [2]_ uniform
    incomplete-beta inversion paired with exact forward/survival PMF summation
    for small counts.  With ``method="normal"``, uses the normal asymptotic
    expansion from Giles and Beentjes (2024) [1]_.  Results are very close to exact but not
    guaranteed to be identical to a reference sampler.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    n : jax.Array
        Number of trials.  Must be non-negative.  Broadcast-compatible
        with ``p``.
    p : jax.Array
        Success probability per trial, in ``[0, 1]``.  Broadcast-compatible
        with ``n``.
    order : int, optional
        Asymptotic expansion order (0, 1, or 2) when ``method="normal"``.
        Ignored for ``method="rational"``.  Defaults to ``2``.
    exact_max : int, optional
        Number of terms in the exact PMF summation for small counts.
        Defaults to ``10``.
    dtype : np.dtype or None, optional
        Output dtype (float or integer).  Defaults to ``float64`` if
        ``jax_enable_x64=True``, otherwise ``float32``.  Integer dtypes
        return ``-1`` for invalid inputs.
    method : {'rational', 'normal'}, optional
        Inverse CDF algorithm to use.  ``'rational'`` (default) is faster and
        more accurate across all ``(n, p)`` regimes; ``'normal'`` uses the
        Giles and Beentjes (2024) normal expansion.

    Returns
    -------
    jax.Array
        Array of binomial counts with the broadcast shape of ``n`` and ``p``.

    References
    ----------
    .. [1] Giles, Michael B., and Casper Beentjes. "Approximation of an
       Inverse of the Incomplete Beta Function." In *Mathematical Software
       – ICMS 2024*, vol. 14749. Springer, 2024.
       https://doi.org/10.1007/978-3-031-64529-7_22.
    .. [2] Temme, N. M. "Asymptotic Inversion of the Incomplete Beta
       Function." *Journal of Computational and Applied Mathematics* 41,
       no. 1–2 (1992): 145–57. https://doi.org/10.1016/0377-0427(92)90244-R.

    Examples
    --------
    >>> import jax
    >>> from pypomp.random.binom import fast_binomial
    >>> key = jax.random.key(0)
    >>> fast_binomial(key, n=10, p=0.3)
    Array(..., dtype=float32)
    >>> draws = fast_binomial(key, n=jax.numpy.full(100_000, 10.0), p=0.3)
    >>> round(float(draws.mean()), 1)
    3.0
    """
    if method not in ("rational", "normal"):
        raise ValueError(
            f"method argument to `fast_binomial` must be 'rational' or 'normal', "
            f"got {method!r}"
        )

    dtype = check_and_canonicalize_user_dtype(float if dtype is None else dtype)
    assert dtype is not None
    if not (
        dtypes.issubdtype(dtype, np.floating) or dtypes.issubdtype(dtype, np.integer)
    ):
        raise ValueError(
            f"dtype argument to `fast_binomial` must be a float or integer dtype, got {dtype}"
        )

    dtype = _get_available_dtype(dtype)
    assert dtype is not None

    if dtypes.issubdtype(dtype, np.integer):
        if dtypes.issubdtype(dtype, np.int64):
            float_dtype = jnp.float64
        else:
            float_dtype = jnp.float32
    else:
        float_dtype = dtype

    float_dtype = _get_available_dtype(float_dtype)
    assert float_dtype is not None

    n_arr, p_arr = jnp.broadcast_arrays(jnp.asarray(n), jnp.asarray(p))
    shape = n_arr.shape
    n_float = n_arr.astype(float_dtype)
    p_float = p_arr.astype(float_dtype)

    if method == "normal":
        u = jax.random.uniform(key, shape, dtype=float_dtype)
        u_min = jnp.finfo(float_dtype).tiny
        u_max = jnp.nextafter(
            jnp.array(1.0, dtype=float_dtype), jnp.array(0.0, dtype=float_dtype)
        )
        u = jnp.clip(u, u_min, u_max)
        x = binominv(
            u,
            n_float,
            p_float,
            order=order,
            exact_max=exact_max,
            dtype=float_dtype,
            method="normal",
        )
        if jnp.issubdtype(dtype, jnp.integer):
            return jnp.nan_to_num(x, nan=-1.0).astype(dtype)
        return x.astype(dtype)

    zero = jnp.array(0.0, dtype=float_dtype)
    half = jnp.array(0.5, dtype=float_dtype)
    one = jnp.array(1.0, dtype=float_dtype)

    invalid = (
        (n_float < zero)
        | (p_float < zero)
        | (p_float > one)
        | jnp.isnan(n_float)
        | jnp.isnan(p_float)
    )
    n_is_zero = n_float == zero
    p_is_zero = p_float == zero
    p_is_one = p_float == one

    flip = p_float > half
    p_s = jnp.clip(jnp.where(flip, one - p_float, p_float), zero, half)
    p_s = jnp.where(invalid, half, p_s)
    n_s = jnp.where(invalid, one, n_float)

    if dtypes.finfo(float_dtype).bits > 32:
        half_eps = jnp.array(0.5, dtype=float_dtype) * jnp.finfo(float_dtype).eps
        u_max = jnp.nextafter(one, zero)
        u = jnp.minimum(
            jax.random.uniform(key, shape, dtype=float_dtype) + half_eps, u_max
        )
        q_u = one - u
        u_s = jnp.where(flip, q_u, u)
        q_s = jnp.where(flip, u, q_u)
        k = _binomial_rational_core(
            u_s, q_s, u_s, None, n_s, p_s, float_dtype, exact_max
        )
    else:
        # Draw symmetric u_sym in (-1, 1) directly so erf_inv avoids 2*u - 1
        # cancellation and flipping p > 0.5 swaps (u, q) and negates u_sym cleanly.
        lo = np.nextafter(
            np.array(-1.0, dtype=float_dtype), np.array(0.0, dtype=float_dtype)
        )
        u_sym = jax.random.uniform(key, shape, dtype=float_dtype, minval=lo, maxval=1.0)
        u = half + half * u_sym
        q_u = half - half * u_sym
        u_s = jnp.where(flip, q_u, u)
        q_s = jnp.where(flip, u, q_u)
        u_sym_s = jnp.where(flip, -u_sym, u_sym)
        k = _binomial_rational_core(
            u_s, q_s, u_s, u_sym_s, n_s, p_s, float_dtype, exact_max
        )

    k = jnp.where(flip, n_s - k, k)
    k = jnp.where(n_is_zero | p_is_zero, zero, jnp.where(p_is_one, n_s, k))
    k = jnp.clip(k, zero, n_s)

    if dtypes.issubdtype(dtype, np.integer):
        return jnp.where(invalid, jnp.array(-1, dtype=dtype), k.astype(dtype))
    return jnp.where(invalid, jnp.array(jnp.nan, dtype=float_dtype), k).astype(dtype)


@jit(static_argnames=["order", "exact_max", "dtype", "method"])
def binominv(
    u: jax.Array,
    n: jax.Array,
    p: jax.Array,
    order: int = 2,
    exact_max: int = 10,
    dtype: np.dtype | None = None,
    method: BinomialMethod = "rational",
) -> jax.Array:
    """Compute the approximate inverse binomial CDF using JAX primitives.

    With ``method="rational"`` (default), uses a loop-free bivariate rational
    approximation to Temme's (1992) [2]_ uniform incomplete-beta inversion
    paired with exact forward/survival PMF summation for small counts.  With
    ``method="normal"``, uses the normal asymptotic expansion from Giles and
    Beentjes (2024) [1]_ with bottom-up exact summation.

    Parameters
    ----------
    u : jax.Array
        Uniform probabilities in ``[0, 1]``.  Scalar or array.
    n : jax.Array
        Number of trials.  Must be a non-negative integer or float.
    p : jax.Array
        Success probability in ``[0, 1]``.
    order : int, optional
        Order of the normal expansion (0, 1, or 2) when ``method="normal"``.
        Ignored for ``method="rational"``.  Defaults to ``2``.
    exact_max : int, optional
        Number of terms in the exact PMF summation for small counts.
        Defaults to ``10``.
    dtype : np.dtype or None, optional
        Floating-point or integer dtype for the return value.  Inferred from
        inputs if ``None``.
    method : {'rational', 'normal'}, optional
        Inverse CDF algorithm to use.  ``'rational'`` (default) or ``'normal'``.

    Returns
    -------
    jax.Array
        Array of binomial quantiles with the broadcast shape of the
        inputs.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    See Also
    --------
    fast_binomial : High-level sampler that wraps this function.

    References
    ----------
    .. [1] Giles, Michael B., and Casper Beentjes. "Approximation of an
       Inverse of the Incomplete Beta Function." In *Mathematical Software
       – ICMS 2024*, vol. 14749. Springer, 2024.
       https://doi.org/10.1007/978-3-031-64529-7_22.
    .. [2] Temme, N. M. "Asymptotic Inversion of the Incomplete Beta
       Function." *Journal of Computational and Applied Mathematics* 41,
       no. 1–2 (1992): 145–57. https://doi.org/10.1016/0377-0427(92)90244-R.
    """
    if method not in ("rational", "normal"):
        raise ValueError(
            f"method argument to `binominv` must be 'rational' or 'normal', "
            f"got {method!r}"
        )

    u, n, p = jnp.broadcast_arrays(u, n, p)
    if branching() and u.ndim and u.size == 1:
        # One element runs unbatched, so each method is computed only if needed.
        x = binominv(
            u.reshape(()),
            n.reshape(()),
            p.reshape(()),
            order=order,
            exact_max=exact_max,
            dtype=dtype,
            method=method,
        )
        return x.reshape(u.shape)
    if dtype is None:
        dtype = jnp.result_type(u, n, p)
        if not dtypes.issubdtype(dtype, np.floating):
            dtype = jnp.dtype(jnp.float32)

    dtype = check_and_canonicalize_user_dtype(dtype)
    assert dtype is not None
    if not (
        dtypes.issubdtype(dtype, np.floating) or dtypes.issubdtype(dtype, np.integer)
    ):
        raise ValueError(
            f"dtype argument to `binominv` must be a float or integer dtype, got {dtype}"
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

    u_float = jnp.asarray(u, dtype=float_dtype)
    n_float = jnp.asarray(n, dtype=float_dtype)
    p_float = jnp.asarray(p, dtype=float_dtype)

    zero = jnp.array(0.0, dtype=float_dtype)
    half = jnp.array(0.5, dtype=float_dtype)
    one = jnp.array(1.0, dtype=float_dtype)
    nan = jnp.array(jnp.nan, dtype=float_dtype)

    invalid_n = (n_float < zero) | jnp.isnan(n_float)
    invalid_p = (p_float < zero) | (p_float > one) | jnp.isnan(p_float)
    invalid_u = (u_float < zero) | (u_float > one) | jnp.isnan(u_float)
    invalid = invalid_n | invalid_p | invalid_u

    n_is_zero = n_float == zero
    u_is_zero = u_float == zero
    u_is_one = u_float == one
    p_is_zero = p_float == zero
    p_is_one = p_float == one

    flip = p_float > half
    p_safe = jnp.clip(jnp.where(flip, one - p_float, p_float), zero, half)
    p_safe = jnp.where(invalid, half, p_safe)
    n_safe = jnp.where(invalid, one, n_float)

    u_clip_min = jnp.finfo(float_dtype).eps
    u_exact_raw = jnp.clip(u_float, zero, one)
    u_flipped = jnp.where(flip, one - u_exact_raw, u_exact_raw)
    q_flipped = jnp.where(flip, u_exact_raw, one - u_exact_raw)
    u_safe = jnp.clip(u_flipped, u_clip_min, one - u_clip_min)

    if method == "rational":
        k_approx = _binomial_rational_core(
            u_flipped, q_flipped, u_safe, None, n_safe, p_safe, float_dtype, exact_max
        )
    else:
        q = one - p_safe
        np_ = n_safe * p_safe
        safe_order = max(0, min(2, int(order)))

        def approx() -> jax.Array:
            """The normal asymptotic expansion's quantile."""
            w = jnp.asarray(ndtri(u_safe), float_dtype)
            w2 = w * w
            npq_ = np_ * q
            sqrt_npq = jnp.sqrt(jnp.maximum(npq_, jnp.finfo(float_dtype).tiny))
            pq = p_safe * q
            args = (u_safe, n_safe, p_safe, q, w, w2, np_, sqrt_npq, pq)
            q_u = (_q_n0, _q_n1, _q_n2)[safe_order](*args)
            k = jnp.clip(jnp.floor(q_u), zero, n_safe)
            # Cap to prevent wild tail divergence of asymptotic expansions when np is small
            max_reasonable = np_ + 6.0 * sqrt_npq + 5.0
            return jnp.floor(jnp.minimum(k, max_reasonable))

        def exact(fallback: Callable[[], jax.Array]) -> jax.Array:
            """The exact quantile, or `fallback` past the first exact_max values."""
            k, found = _binom_bottom_up(
                u_flipped, n_safe, p_safe, float_dtype, exact_max
            )
            return jnp.clip(where_lazy(found, lambda: k, fallback), zero, n_safe)

        x_cutoff = 10
        np_cutoff = 4.0

        small = np_ < np_cutoff
        k_large = where_lazy(small, lambda: jnp.zeros_like(np_), approx)
        k_approx = where_lazy(
            small | (k_large < x_cutoff),
            lambda: exact(lambda: where_lazy(small, approx, lambda: k_large)),
            lambda: k_large,
        )

    k_result = jnp.where(flip, n_safe - k_approx, k_approx)
    k_result = jnp.where(n_is_zero, zero, k_result)
    k_result = jnp.where(u_is_zero, zero, k_result)
    k_result = jnp.where(u_is_one, n_safe, k_result)
    k_result = jnp.where(p_is_zero, zero, k_result)
    k_result = jnp.where(p_is_one, n_safe, k_result)
    k_result = jnp.clip(k_result, zero, n_safe)
    k_result = jnp.where(invalid, nan, k_result)

    if dtypes.issubdtype(dtype, np.integer):
        return jnp.nan_to_num(k_result, nan=-1.0).astype(dtype)
    return k_result.astype(dtype)


# ---------------------------------------------------------------------------
# Normal expansion (Giles and Beentjes 2024) helpers
# ---------------------------------------------------------------------------


def _binom_bottom_up(
    u: jax.Array,
    n: jax.Array,
    p: jax.Array,
    dtype,
    max_k: int = 20,
) -> tuple[jax.Array, jax.Array]:
    """
    Compute the exact inverse CDF for small k by accumulating the binomial CDF.
    Includes protection against numerical stalling in the tail.

    Returns the quantile and whether it is below `max_k`; where it is not, the
    quantile is 0 and the caller supplies another.
    """
    tiny = jnp.finfo(dtype).tiny
    epsilon = jnp.finfo(dtype).eps

    q = jnp.clip(1.0 - p, tiny, 1.0)
    p_safe = jnp.clip(p, 0.0, 1.0)
    q_safe = jnp.clip(q, tiny, 1.0)
    ratio_multiplier = p_safe / q_safe

    log_q = jnp.log1p(-p_safe)
    pmf = jnp.where(
        n == 0.0,
        1.0,
        jnp.exp(n * log_q),
    )
    cdf = pmf

    found = cdf >= u

    result = jnp.zeros_like(u)

    stall_threshold = 1.0 - (epsilon * 10.0)

    def step(i: int, pmf, cdf, result, found):
        num = jnp.maximum(n - (i - 1), 0.0)
        pmf = pmf * (num / i) * ratio_multiplier
        cdf = cdf + pmf
        is_stalled = (cdf > stall_threshold) & (pmf < epsilon)
        found_now = (cdf >= u) | is_stalled
        is_new_discovery = jnp.logical_and(~found, found_now)
        result = jnp.where(is_new_discovery, jnp.full_like(result, i), result)
        return pmf, cdf, result, jnp.logical_or(found, found_now)

    if branching() and jnp.ndim(u) == 0:

        def from_(i: int, state):
            if i >= max_k:
                return state[2], state[3]
            if i < 3 or i % 2 == 0:
                return from_(i + 1, step(i, *state))
            return lax.cond(
                state[3],
                lambda: (state[2], state[3]),
                lambda: from_(i + 1, step(i, *state)),
            )

        return from_(1, (pmf, cdf, result, found))

    state = (pmf, cdf, result, found)
    for i in range(1, max_k):
        state = step(i, *state)
    return state[2], state[3]


def _q_n0(
    u: jax.Array,
    n: jax.Array,
    p: jax.Array,
    q: jax.Array,
    w: jax.Array,
    w2: jax.Array,
    np_: jax.Array,
    sqrt_npq: jax.Array,
    pq: jax.Array,
) -> jax.Array:
    """
    Computes the Q_N0 approximation (Order 0) from Giles and Beentjes (2024).

    Q_N0 = np + sqrt(npq)w + (2 + 2p + (q-p)w^2) / 6
    """
    return np_ + sqrt_npq * w + (2.0 + 2.0 * p + (q - p) * w2) / 6.0


def _q_n1(
    u: jax.Array,
    n: jax.Array,
    p: jax.Array,
    q: jax.Array,
    w: jax.Array,
    w2: jax.Array,
    np_: jax.Array,
    sqrt_npq: jax.Array,
    pq: jax.Array,
) -> jax.Array:
    """
    Computes the Q_N1 approximation (Order 1) from Giles and Beentjes (2024).

    Q_N1 = Q_N0 + ((-2+14pq)w + (-1-2pq)w^3) / (72 * sqrt(npq))
    """
    q_n0 = _q_n0(u, n, p, q, w, w2, np_, sqrt_npq, pq)
    w3 = w2 * w
    numerator_t2 = (-2.0 + 14.0 * pq) * w + (-1.0 - 2.0 * pq) * w3
    denominator_t2 = 72.0 * sqrt_npq
    tiny = jnp.finfo(w.dtype).tiny
    term2 = numerator_t2 / jnp.maximum(denominator_t2, tiny)
    npq_ = sqrt_npq * sqrt_npq
    term2 = jnp.where(npq_ < 1.0, 0.0, term2)
    return q_n0 + term2


def _q_n2(
    u: jax.Array,
    n: jax.Array,
    p: jax.Array,
    q: jax.Array,
    w: jax.Array,
    w2: jax.Array,
    np_: jax.Array,
    sqrt_npq: jax.Array,
    pq: jax.Array,
) -> jax.Array:
    """
    Computes the Q_N2 approximation (Order 2) from Giles and Beentjes (2024).

    Q_N2 = Q_N1 + ((p-q)(2+pq)(16-7w^2-3w^4)) / (1620 * npq)
    """
    q_n1 = _q_n1(u, n, p, q, w, w2, np_, sqrt_npq, pq)
    w3 = w2 * w
    w4 = w3 * w
    npq_ = sqrt_npq * sqrt_npq
    numerator_t3 = (p - q) * (2.0 + pq) * (16.0 - 7.0 * w2 - 3.0 * w4)
    denominator_t3 = 1620.0 * npq_
    tiny = jnp.finfo(w.dtype).tiny
    term3 = numerator_t3 / jnp.maximum(denominator_t3, tiny)
    term3 = jnp.where(npq_ < 1.0, 0.0, term3)
    return q_n1 + term3

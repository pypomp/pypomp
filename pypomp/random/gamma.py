"""
JAX implementation of the inverse Gamma CDF approximation and Gamma sampler.

Provides a cube-root Cornish-Fisher sampler and the asymptotic incomplete-gamma
inversion of Temme (1992), both paired with Stuart's (1962) log-space shape
boosting.
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import dtypes

from ._branch import jit
from ._dtype_helpers import _get_available_dtype, check_and_canonicalize_user_dtype
from ._ndtri import ndtri
from ._polyval import polyval


@jit(static_argnames=["adjustment_size", "dtype", "newton_steps", "method"])
def fast_gamma(
    key: jax.Array,
    alpha: jax.Array,
    dtype: np.dtype | None = None,
    adjustment_size: int = 3,
    newton_steps: int = 3,
    method: Literal["cuberoot", "temme"] = "cuberoot",
) -> jax.Array:
    """Sample Gamma random variates using a GPU-optimized loop-free algorithm.

    Generates Gamma(alpha, 1)-distributed samples by drawing a base variate at
    boosted shape ``alpha + adjustment_size`` and applying Stuart's (1962) [2]_
    shape-boosting identity in log-space:

    .. math::
        G_\\alpha = G_{\\alpha + k} \\exp\\!\\left(
            -\\sum_{j=0}^{k-1} \\frac{E_j}{\\alpha + j}
        \\right),

    where :math:`E_j \\stackrel{\\text{i.i.d.}}{\\sim} \\mathrm{Exponential}(1)`.
    With ``method="cuberoot"`` (default), the base draw uses a degree-(8, 3)
    cube-root Cornish-Fisher polynomial evaluated on a standard normal, which
    fuses into a single GPU kernel with the boosts.  With ``method="temme"``,
    the base draw uses Temme's (1992) [1]_ log-space Newton inversion to match
    :func:`gammainv`.  Results are very close to exact but not guaranteed to be
    identical to a reference sampler.

    Parameters
    ----------
    key : jax.Array
        JAX PRNG key.
    alpha : jax.Array
        Shape parameter(s) for the Gamma(alpha, 1) distribution.  Must
        be positive.
    dtype : np.dtype or None, optional
        Floating-point output dtype.  Defaults to ``float64`` if
        ``jax_enable_x64=True``, otherwise ``float32``.
    adjustment_size : int, optional
        Number of Stuart (1962) shape-boosting terms to apply for
        small-``alpha`` accuracy.  Defaults to ``3``.
    newton_steps : int, optional
        Number of log-space Newton-Raphson refinement steps when
        ``method="temme"``.  Ignored for ``method="cuberoot"``.  Defaults to
        ``3``.
    method : {'cuberoot', 'temme'}, optional
        Base quantile approximation for ``Gamma(alpha + adjustment_size, 1)``.
        ``'cuberoot'`` (default) is faster on GPU; ``'temme'`` matches
        :func:`gammainv`.

    Returns
    -------
    jax.Array
        Gamma samples with the same shape as ``alpha``.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> from pypomp.random import fast_gamma
    >>> fast_gamma(jax.random.key(0), alpha=jnp.array(2.0))
    Array(..., dtype=float32)
    >>> draws = fast_gamma(jax.random.key(0), alpha=jnp.full(100_000, 2.0))
    >>> round(float(draws.mean()), 1)
    2.0

    References
    ----------
    .. [1] Temme, N. M. "Asymptotic Inversion of Incomplete Gamma
       Functions." *Mathematics of Computation* 58, no. 198 (1992):
       755–64. https://doi.org/10.2307/2153214.
    .. [2] Stuart, A. "Gamma-Distributed Products of Independent Random
       Variables." *Biometrika* 49, no. 3–4 (1962): 564–65.
       https://doi.org/10.1093/biomet/49.3-4.564.
    """
    if method not in ("cuberoot", "temme"):
        raise ValueError(
            f"method argument to `fast_gamma` must be 'cuberoot' or 'temme', "
            f"got {method!r}"
        )

    dtype = check_and_canonicalize_user_dtype(float if dtype is None else dtype)
    assert dtype is not None

    if not dtypes.issubdtype(dtype, np.floating):
        raise ValueError(
            f"dtype argument to `fast_gamma` must be a float dtype, got {dtype}"
        )

    dtype = _get_available_dtype(dtype)
    assert dtype is not None

    alpha_dtype = jnp.asarray(alpha, dtype=dtype)
    shape = alpha_dtype.shape
    zero = jnp.array(0.0, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    alpha_invalid = alpha_dtype <= zero
    alpha_safe = jnp.where(alpha_invalid, one, alpha_dtype)

    if adjustment_size > 0:
        key_base, key_adj = jax.random.split(key)
        exp_adj = jax.random.exponential(
            key_adj, (adjustment_size,) + shape, dtype=dtype
        )
        k = jnp.arange(adjustment_size, dtype=dtype).reshape(
            (adjustment_size,) + (1,) * len(shape)
        )
        boost = -jnp.sum(exp_adj / (alpha_safe[None, ...] + k), axis=0)
    else:
        key_base = key
        boost = None

    alpha_base = alpha_safe + jnp.array(adjustment_size, dtype=dtype)

    if method == "cuberoot":
        x_norm = jax.random.normal(key_base, shape, dtype=dtype)
        y = _cuberoot_quantile(x_norm, alpha_base, dtype)
        x = alpha_base * (y * y * y)
        if boost is not None:
            x = x * jnp.exp(boost)
    else:
        # Clip at the uniform lattice spacing so only u == 0 is shifted away
        # from the boundary without truncating float64 tails.
        eps = float(jnp.finfo(dtype).eps)
        u_base = jnp.clip(
            jax.random.uniform(key_base, shape, dtype=dtype), eps, 1.0 - eps
        )
        z = _gammainv_log_lambda(
            u_base, alpha_base, dtype=dtype, newton_steps=newton_steps
        )
        if boost is not None:
            z = z + boost
        x = alpha_base * jnp.exp(z)

    nan = jnp.array(jnp.nan, dtype=dtype)
    x = jnp.where(alpha_invalid, nan, jnp.where(x < zero, zero, x))

    return x.astype(dtype)


@jit(static_argnames=["dtype", "newton_steps"])
def gammainv(
    u: jax.Array,
    alpha: jax.Array,
    dtype: np.dtype | None = None,
    newton_steps: int = 3,
) -> jax.Array:
    """Compute the approximate inverse Gamma CDF using JAX primitives.

    Vectorised implementation following the asymptotic inversion method
    from Temme (1992) [1]_.  The approximation is most accurate for large
    ``alpha`` (at least four significant digits for ``alpha >= 2``).

    Parameters
    ----------
    u : jax.Array
        Uniform probabilities in ``[0, 1]``.  Scalar or array.
    alpha : jax.Array
        Gamma shape parameter(s).  Must be positive.  Broadcast-
        compatible with ``u``.
    dtype : np.dtype or None, optional
        Floating-point dtype for computation.  Inferred from inputs if
        ``None``.
    newton_steps : int, optional
        Number of Newton-Raphson refinement iterations.  Defaults to
        ``3``.

    Returns
    -------
    jax.Array
        Array of Gamma quantiles with the broadcast shape of ``u`` and
        ``alpha``.

    Notes
    -----
    For speed and accuracy metrics, see the `Quant Tests <https://pypomp.github.io/
    quant/tests/samplers/test.html>`_.

    See Also
    --------
    fast_gamma : High-level sampler that wraps this function.

    References
    ----------
    .. [1] Temme, N. M. "Asymptotic Inversion of Incomplete Gamma
       Functions." *Mathematics of Computation* 58, no. 198 (1992):
       755–64. https://doi.org/10.2307/2153214.
    """
    u, alpha = jnp.broadcast_arrays(u, alpha)
    if dtype is None:
        dtype = jnp.result_type(u, alpha)
        if not dtypes.issubdtype(dtype, np.floating):
            dtype = jnp.dtype(jnp.float32)

    dtype = check_and_canonicalize_user_dtype(dtype)
    assert dtype is not None
    if not (
        dtypes.issubdtype(dtype, np.floating) or dtypes.issubdtype(dtype, np.integer)
    ):
        raise ValueError(
            f"dtype argument to `gammainv` must be a float or integer dtype, got {dtype}"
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
    alpha_float = jnp.asarray(alpha, dtype=float_dtype)

    zero = jnp.array(0.0, dtype=float_dtype)
    one = jnp.array(1.0, dtype=float_dtype)

    alpha_invalid = alpha_float <= zero
    alpha_safe = jnp.where(alpha_invalid, one, alpha_float)

    z = _gammainv_log_lambda(
        u_float, alpha_safe, dtype=float_dtype, newton_steps=newton_steps
    )
    x = alpha_safe * jnp.exp(z)

    nan = jnp.array(jnp.nan, dtype=float_dtype)
    inf = jnp.array(jnp.inf, dtype=float_dtype)

    x = jnp.where(u_float < zero, nan, x)
    x = jnp.where(u_float == zero, zero, x)
    x = jnp.where(u_float == one, inf, x)
    x = jnp.where(u_float > one, nan, x)
    x = jnp.where(alpha_invalid, nan, x)
    x = jnp.where(x < zero, zero, x)

    if dtypes.issubdtype(dtype, np.integer):
        x = jnp.where(jnp.isnan(x) | jnp.isinf(x), -1.0, x)
        return x.astype(dtype)
    return x.astype(dtype)


# Degree-(8, 3) polynomial table for (Gamma(a, 1) / a)^(1/3) in t = x / sqrt(a)
# and u = 1 / a, ordered highest power first in t (rows) and u (columns).
# Exact leading asymptotics (1, 1/3, 0, -1/324 at u=0; -1/9 at t=0, u^1) are
# constrained so accuracy improves monotonically as a -> inf.
_CUBEROOT_COEFFS: tuple[tuple[float, float, float, float], ...] = (
    (
        -7.071945581027411e-06,
        -1.2381584443223813e-05,
        1.9104528615121015e-05,
        -4.161490748371198e-06,
    ),
    (
        2.4216722181661294e-05,
        -5.991201989039037e-05,
        1.8577507174727016e-05,
        6.740932165893422e-06,
    ),
    (
        0.0005803487824744535,
        -0.0005004935292100271,
        -7.378094337597533e-05,
        1.997476714144735e-05,
    ),
    (
        0.00029649343202317125,
        0.00038087284674549944,
        -0.0001147351462974635,
        -0.0001286710090492326,
    ),
    (
        -0.0014916586643363688,
        0.0029924354062500474,
        4.3094053118327056e-05,
        0.0008112750892796746,
    ),
    (
        -0.002330330845717586,
        -0.00012778782104169045,
        -0.0016839779225882973,
        -1.0 / 324.0,
    ),
    (
        -0.006091501360626325,
        0.0008720409105858809,
        0.0036099596901601086,
        0.0,
    ),
    (
        -0.000264000714184508,
        -0.0021986940357447025,
        0.009267120565521246,
        1.0 / 3.0,
    ),
    (
        0.005274231644574457,
        -0.006419251573590396,
        -1.0 / 9.0,
        1.0,
    ),
)


def _cuberoot_quantile(x: jax.Array, alpha_base: jax.Array, dtype) -> jax.Array:
    """Approximate ``(Gamma(alpha_base, 1) / alpha_base) ** (1/3)`` from normal ``x``."""
    inv_a = jnp.array(1.0, dtype=dtype) / alpha_base
    t = x * lax.rsqrt(alpha_base)
    c0, c1, c2, c3 = _CUBEROOT_COEFFS[0]
    y = ((c0 * inv_a + c1) * inv_a + c2) * inv_a + c3
    for c0, c1, c2, c3 in _CUBEROOT_COEFFS[1:]:
        row = ((c0 * inv_a + c1) * inv_a + c2) * inv_a + c3
        y = y * t + row
    return jnp.maximum(y, jnp.array(jnp.finfo(dtype).tiny, dtype=dtype))


def _gammainv_log_lambda(
    u_float: jax.Array,
    alpha_safe: jax.Array,
    dtype,
    newton_steps: int = 3,
) -> jax.Array:
    """Compute ``z = log(gammainv(u, alpha) / alpha)`` via Temme (1992)."""
    one = jnp.array(1.0, dtype=dtype)
    inv_alpha = one / alpha_safe
    eta_0 = ndtri(u_float) * lax.rsqrt(alpha_safe)
    e1, e2, e3, e4 = _compute_epsilon(eta_0, dtype)
    # Horner evaluation of sum_{k=1}^4 eps_k(eta_0) * alpha^{-k}
    correction = (((e4 * inv_alpha + e3) * inv_alpha + e2) * inv_alpha + e1) * inv_alpha
    eta = eta_0 + correction
    return _solve_log_lambda_from_eta(eta, dtype, newton_steps=newton_steps)


_LAM_GUESS_COEFFS: tuple[float, ...] = (
    -1.0 / 270.0,
    1.0 / 36.0,
    1.0 / 3.0,
    1.0,
    1.0,
)

_LAM_GUESS_COEFFS_ARR = np.array(_LAM_GUESS_COEFFS, dtype=np.float64)


def _solve_log_lambda_from_eta(
    eta: jax.Array, dtype, newton_steps: int = 3
) -> jax.Array:
    """Invert ``1/2 * eta^2 = lambda - 1 - ln(lambda)`` for ``z = ln(lambda)``.

    Uses a log-space Newton-Raphson solver to prevent left-tail underflow,
    avoid NaN gradients, and converge in fewer steps.
    """
    zero = jnp.array(0.0, dtype=dtype)
    one = jnp.array(1.0, dtype=dtype)
    half = jnp.array(0.5, dtype=dtype)

    eta2 = eta * eta

    lam_guess = polyval(_LAM_GUESS_COEFFS_ARR.astype(dtype), eta)

    z_guess = jnp.where(
        lam_guess <= jnp.array(0.01, dtype=dtype),
        -half * eta2,
        jnp.log(jnp.maximum(lam_guess, jnp.array(1e-10, dtype=dtype))),
    )

    small_thresh = jnp.array(1e-6, dtype=dtype)

    def newton_step(z_curr):
        # Use expm1 to avoid precision loss near z=0 (lambda=1)
        expm1_z = jnp.expm1(z_curr)
        val = expm1_z - z_curr - half * eta2
        grad = expm1_z
        # Avoid division by zero at z=0 (eta=0)
        grad_is_small = jnp.abs(grad) < small_thresh
        safe_grad = jnp.where(grad_is_small, one, grad)
        step = jnp.where(grad_is_small, zero, val / safe_grad)
        return z_curr - step

    z = z_guess
    for _ in range(newton_steps):
        z = newton_step(z)

    return z


_E1_COEFFS: tuple[float, ...] = (
    -3224618478943.0 / 170264214140233973760000.0,
    12699400547.0 / 153146779782796800000.0,
    -756882301459.0 / 445517904822681600000.0,
    -449.0 / 1595917323000.0,
    119937661.0 / 30505427656704000.0,
    -2152217.0 / 127673385840000.0,
    2745493.0 / 84737299046400.0,
    1231.0 / 15913705500.0,
    -454973.0 / 498845952000.0,
    37.0 / 9797760.0,
    -101.0 / 16329600.0,
    -11.0 / 382725.0,
    5.0 / 18144.0,
    -7.0 / 6480.0,
    1.0 / 1620.0,
    1.0 / 36.0,
    -1.0 / 3.0,
)

_E2_COEFFS: tuple[float, ...] = (
    52310527831.0 / 343186061137920000.0,
    -311266223.0 / 899963447040000.0,
    -100824673.0 / 571976768563200.0,
    919081.0 / 185177664000.0,
    -9281803.0 / 436490208000.0,
    10217.0 / 251942400.0,
    109.0 / 1749600.0,
    -1579.0 / 2099520.0,
    533.0 / 204120.0,
    -7.0 / 2592.0,
    -7.0 / 405.0,
)

_E3_COEFFS: tuple[float, ...] = (
    987512909021.0 / 514779091706880000.0,
    -69980826653.0 / 39598391669760000.0,
    -1359578327.0 / 129994720128000.0,
    14408797.0 / 246903552000.0,
    -18442139.0 / 130947062400.0,
    346793.0 / 5290790400.0,
    29233.0 / 36741600.0,
    -63149.0 / 20995200.0,
    449.0 / 102060.0,
)

_E4_COEFFS: tuple[float, ...] = (
    636178018081.0 / 48260539847520000.0,
    -16004851139.0 / 26398927779840000.0,
    -16968489929.0 / 194992080192000.0,
    1981235233.0 / 6666395904000.0,
    -449882243.0 / 982102968000.0,
    -269383.0 / 4232632320.0,
    319.0 / 183708.0,
)

_E1_COEFFS_ARR = np.array(_E1_COEFFS, dtype=np.float64)
_E2_COEFFS_ARR = np.array(_E2_COEFFS, dtype=np.float64)
_E3_COEFFS_ARR = np.array(_E3_COEFFS, dtype=np.float64)
_E4_COEFFS_ARR = np.array(_E4_COEFFS, dtype=np.float64)


def _compute_epsilon(
    eta: jax.Array, dtype
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Computes epsilon_1 through epsilon_4 using Horner's method.
    """
    e1 = polyval(_E1_COEFFS_ARR.astype(dtype), eta)
    e2 = polyval(_E2_COEFFS_ARR.astype(dtype), eta)
    e3 = polyval(_E3_COEFFS_ARR.astype(dtype), eta)
    e4 = polyval(_E4_COEFFS_ARR.astype(dtype), eta)
    return e1, e2, e3, e4

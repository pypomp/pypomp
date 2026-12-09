"""Samplers for vectorized measles ``rproc`` functions, driven by pre-drawn uniforms.

Each vectorized ``rproc`` draws all of a step's uniforms with a single PRNG call
and feeds them through these inverse-CDF transforms, avoiding per-particle key
splits.

:func:`euler_exits` ends in an optimization barrier, so XLA gives each class's
exits its own GPU kernel. Without it, XLA fuses a whole Euler step into one
kernel that, with many particles, runs at about half the speed of the split
version on A40 and V100 GPUs. The CuTe backend treats the barrier as a no-op.
"""

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import dtypes

from pypomp.random import binominv, poissoninv
from pypomp.random._ndtri import ndtri
from pypomp.random.gamma import _log_rational_quantile

GAMMA_ADJ = 3  # Same adjustment count as fast_gamma's default.
N_GAMMA_UNIFORMS = 1 + GAMMA_ADJ
U_MAX = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
_SQRT2 = float(np.sqrt(2.0))


def _normal_from_uniform(u, dtype):
    """Map uniform ``u`` in (0, 1) to a standard normal variate."""
    if dtypes.finfo(dtype).bits > 32:
        return ndtri(u)
    u_sym = (u - jnp.array(0.5, dtype=dtype)) * jnp.array(2.0, dtype=dtype)
    return jnp.array(_SQRT2, dtype=dtype) * lax.erf_inv(u_sym)


def gamma(u, alpha):
    """fast_gamma (rational) from ``N_GAMMA_UNIFORMS`` rows of uniforms ``u``."""
    dtype = u.dtype
    eps = float(jnp.finfo(dtype).eps)
    half_eps = 0.5 * eps
    u_max = float(np.nextafter(np.array(1.0, dtype=dtype), np.array(0.0, dtype=dtype)))
    alpha = jnp.broadcast_to(jnp.asarray(alpha, dtype=dtype), u.shape[1:])
    alpha_base = alpha + jnp.array(GAMMA_ADJ, dtype=dtype)
    u_base = jnp.clip(u[0] + jnp.array(half_eps, dtype=dtype), half_eps, u_max)
    x_norm = _normal_from_uniform(u_base, dtype)
    z = _log_rational_quantile(x_norm, alpha_base, dtype)
    # Stuart (1962) shape-boosting identity in log-space.
    for j in range(GAMMA_ADJ):
        u_j = jnp.minimum(u[j + 1], 1.0 - eps)
        z = z + jnp.log1p(-u_j) / (alpha + jnp.array(j, dtype=dtype))
    return alpha_base * jnp.exp(z)


def poisson(u, lam):
    """fast_poisson (rational) from pre-drawn uniforms."""
    dtype = u.dtype
    half_eps = 0.5 * float(jnp.finfo(dtype).eps)
    u_max = float(np.nextafter(np.array(1.0, dtype=dtype), np.array(0.0, dtype=dtype)))
    lam = jnp.broadcast_to(jnp.asarray(lam, dtype=dtype), u.shape)
    is_zero = lam == 0.0
    lam_pos = jnp.where(is_zero, jnp.array(1.0, dtype=dtype), lam)
    u_centered = jnp.clip(u + jnp.array(half_eps, dtype=dtype), half_eps, u_max)
    x = poissoninv(u_centered, lam_pos, method="rational")
    return jnp.where(is_zero, jnp.array(0.0, dtype=dtype), x)


def binom(u, n, p):
    """fast_binomial (rational) from pre-drawn uniforms."""
    dtype = u.dtype
    half_eps = 0.5 * float(jnp.finfo(dtype).eps)
    u_max = float(np.nextafter(np.array(1.0, dtype=dtype), np.array(0.0, dtype=dtype)))
    u_centered = jnp.clip(u + jnp.array(half_eps, dtype=dtype), half_eps, u_max)
    return binominv(
        u_centered,
        n,
        jnp.broadcast_to(jnp.clip(p, 0.0, 1.0), u.shape),
        method="rational",
    )


def euler_probs(r0, r1, dt):
    """Probabilities of staying, leaving via rate r0, and via rate r1 over one step."""
    r_sum = r0 + r1
    p_stay = jnp.exp(-r_sum * dt)
    scale = (1.0 - p_stay) / r_sum
    return p_stay, r0 * scale, r1 * scale


def multinom_exits(u0, u1, n, p0, p1):
    """Counts leaving a class of size n with exit probabilities p0 and p1."""
    x0 = binom(u0, n, p0)
    p_rem = 1.0 - p0
    x1 = binom(u1, n - x0, p1 / jnp.where(p_rem > 0.0, p_rem, 1.0))
    return x0, x1


def euler_exits(u0, u1, n, r0, r1, dt):
    """Euler-multinomial counts leaving a class via rates r0 and r1 over one step."""
    _, p0, p1 = euler_probs(r0, r1, dt)
    return lax.optimization_barrier(multinom_exits(u0, u1, n, p0, p1))

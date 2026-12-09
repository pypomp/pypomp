from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pypomp.random as ppr
from tests.helpers.assertions import check_moments, jax_x64_enabled

GammaMethod = Literal["rational", "temme"]


@pytest.mark.parametrize("method", ["rational", "temme"])
def test_gamma_basics(method: GammaMethod) -> None:
    key = jax.random.key(0)
    alpha = jnp.array([1.0, 2.0, 3.0])
    x = ppr.fast_gamma(key, alpha, method=method)
    assert x.shape == (3,)
    assert x.dtype == jnp.float32
    assert x.min() >= 0

    x_scalar = ppr.fast_gamma(key, jnp.array(2.0), method=method)
    assert x_scalar.shape == ()
    assert x_scalar >= 0


@pytest.mark.parametrize("method", ["rational", "temme"])
def test_gamma_dtypes(method: GammaMethod) -> None:
    key = jax.random.key(0)
    alpha = jnp.array([1.0, 2.0, 3.0])

    x_float32 = ppr.fast_gamma(key, alpha, dtype=jnp.float32, method=method)
    assert x_float32.dtype == jnp.float32

    x_default = ppr.fast_gamma(key, alpha, method=method)
    assert x_default.dtype == jnp.float32

    with jax_x64_enabled():
        x_float64 = ppr.fast_gamma(key, alpha, dtype=jnp.float64, method=method)
        assert x_float64.dtype == jnp.float64

        x_default_x64 = ppr.fast_gamma(key, alpha, method=method)
        assert x_default_x64.dtype == jnp.float64


def test_gamma_custom_accuracy_args() -> None:
    key = jax.random.key(12345)
    alpha = jnp.array([1.0, 2.0, 5.0, 10.0])

    # 1. Test Temme method with default newton_steps=3
    x_temme = ppr.fast_gamma(key, alpha, method="temme")
    assert x_temme.shape == (4,)
    assert x_temme.min() >= 0

    # 2. In float32 with adjustment_size >= 3 a rational fit inverts Temme's
    # equation, so newton_steps matters only with a smaller boost.
    x_5steps = ppr.fast_gamma(key, alpha, newton_steps=5, method="temme")
    assert jnp.array_equal(x_temme, x_5steps)

    def temme_adj2(steps: int) -> jax.Array:
        return ppr.fast_gamma(
            key, alpha, adjustment_size=2, newton_steps=steps, method="temme"
        )

    x_adj2 = temme_adj2(3)
    assert temme_adj2(0).min() >= 0
    assert not jnp.allclose(x_adj2, temme_adj2(0), rtol=1e-6, atol=1e-6)
    assert jnp.allclose(x_adj2, temme_adj2(5), rtol=1e-4, atol=1e-4)

    # 3. Test adjustment_size=0, non-positive alpha, and invalid method
    for method in ("rational", "temme"):
        x_no_adj = ppr.fast_gamma(
            key, jnp.array([3.0, 5.0, 10.0]), adjustment_size=0, method=method
        )
        assert x_no_adj.shape == (3,)
        assert jnp.all(jnp.isfinite(x_no_adj) & (x_no_adj >= 0))

        x_bad = ppr.fast_gamma(key, jnp.array([0.0, -1.0, 2.0]), method=method)
        assert jnp.isnan(x_bad[0]) and jnp.isnan(x_bad[1]) and jnp.isfinite(x_bad[2])

    with pytest.raises(ValueError, match="method"):
        ppr.fast_gamma(key, alpha, method="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["rational", "temme"])
def test_gamma_grad_and_float64_tails(method: GammaMethod) -> None:
    key = jax.random.key(7)
    alpha = jnp.array([0.5, 2.0, 10.0], dtype=jnp.float32)
    grad = jax.grad(lambda a: jnp.sum(ppr.fast_gamma(key, a, method=method)))(alpha)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(grad > 0)

    # Dtype-aware clipping preserves float64 precision beyond float32's 1e-7 floor.
    with jax_x64_enabled():
        u = jnp.array([1e-10, 1.0 - 1e-10], dtype=jnp.float64)
        a = jnp.full((2,), 10.0, dtype=jnp.float64)
        q = ppr.gammainv(u, a, dtype=jnp.float64)
        assert jnp.all(jnp.isfinite(q))
        assert q[0] < 1.5 and q[1] > 35.0


@pytest.mark.parametrize("method", ["rational", "temme"])
def test_gamma_moments(method: GammaMethod) -> None:
    key = jax.random.key(456)
    alpha_vals = [0.01, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 50.0, 100.0]
    n_samples = 100000

    for alpha in alpha_vals:
        alpha_arr = jnp.full((n_samples,), alpha, dtype=jnp.float32)
        samples = ppr.fast_gamma(key, alpha_arr, method=method)

        # Theoretical moments for Gamma(shape=alpha, scale=1)
        mean_th = alpha
        var_th = alpha
        if alpha > 0:
            skew_th = 2.0 / np.sqrt(alpha)
        else:
            skew_th = 0.0

        check_moments(
            dist_name="Gamma",
            params_str=f"alpha={alpha}",
            samples=np.array(samples),
            mean_th=mean_th,
            var_th=var_th,
            skew_th=skew_th,
            mean_tol=(0.02, 0.03),
            var_tol=(0.03, 0.03),
            skew_tol=(0.10, 0.06),
            check_skew=(alpha > 0.5),
        )


def test_gamma_rational_base_accuracy() -> None:
    from scipy import stats

    from pypomp.random.gamma import _log_rational_quantile

    x = np.linspace(-5.4, 5.4, 501)
    u = stats.norm.cdf(x)
    for alpha in (3.0, 5.0, 10.0, 100.0):
        exact = stats.gamma.ppf(u, alpha)
        x_f32 = jnp.asarray(x, dtype=jnp.float32)
        a_f32 = jnp.full_like(x_f32, alpha)
        approx_f32 = np.asarray(
            a_f32 * jnp.exp(_log_rational_quantile(x_f32, a_f32, jnp.float32)),
            dtype=np.float64,
        )
        rel_f32 = np.max(np.abs(approx_f32 - exact) / exact)
        assert rel_f32 < 5e-6, (
            f"float32 max rel err too high at alpha={alpha}: {rel_f32}"
        )

        with jax_x64_enabled():
            x_f64 = jnp.asarray(x, dtype=jnp.float64)
            a_f64 = jnp.full_like(x_f64, alpha)
            approx_f64 = np.asarray(
                a_f64 * jnp.exp(_log_rational_quantile(x_f64, a_f64, jnp.float64)),
                dtype=np.float64,
            )
            rel_f64 = np.max(np.abs(approx_f64 - exact) / exact)
            assert rel_f64 < 5e-7, (
                f"float64 max rel err too high at alpha={alpha}: {rel_f64}"
            )


def test_temme_log_lambda_rational_matches_newton() -> None:
    from pypomp.random.gamma import _log_lambda_rational, _solve_log_lambda_from_eta

    eta = jnp.linspace(-3.6, 3.6, 2001, dtype=jnp.float32)
    with jax_x64_enabled():
        ref = np.asarray(
            _solve_log_lambda_from_eta(
                jnp.asarray(eta, dtype=jnp.float64), jnp.float64, newton_steps=8
            )
        )
    fit = np.asarray(_log_lambda_rational(eta), dtype=np.float64)
    # Float32 rounding, not the fit, sets this bound at the ends of the range.
    assert np.all(np.abs(fit - ref) <= 2e-6 * np.maximum(1.0, np.abs(ref)))

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradefe  # noqa: F401  (x64)
from gradefe.efe import envs, imagine
from gradefe.efe.objective import ALL_TERMS, beta_terms
from gradefe.efe.world import BLLWorldModel


@functools.lru_cache
def _pendulum_model(n=400):
    """World model with latent = observation of the pendulum, q(θ) fitted to random transitions."""
    env = envs.pendulum()
    k = jax.random.split(jax.random.PRNGKey(42), 6)
    S = jnp.stack([jax.random.uniform(k[0], (n,), minval=-np.pi, maxval=np.pi),
                   jax.random.uniform(k[1], (n,), minval=-8.0, maxval=8.0)], 1)
    U = jax.random.uniform(k[2], (n, 1), minval=-2.0, maxval=2.0)
    Sn = jax.vmap(env.step)(S, U, jax.random.split(k[3], n))
    X = jax.vmap(env.observe)(S, jax.random.split(k[4], n))
    Xn = jax.vmap(env.observe)(Sn, jax.random.split(k[5], n))
    m = BLLWorldModel(3, 1, 3, k_phi=16, k_psi=16, hidden=32)
    return m, m.conjugate_refresh(m.init(jax.random.PRNGKey(0)), X, U, Xn, X, X)


X0 = jnp.array([-1.0, 0.0, 0.0])        # hanging


def test_free_energy_is_cost_plus_uniform_prior_constant():
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    q, key = imagine.init_q(10, 1, 3), jax.random.PRNGKey(0)
    ls = imagine.rollout(m, p, task, q, X0, key, 2.0, 8)
    F = imagine.free_energy(m, p, task, q, X0, key, 2.0, n_mc=8)
    np.testing.assert_allclose(F, ls.sum(1).mean() + 10 * np.log(4.0))


def test_act_mode_is_squashed_density_mode():
    q = {"mu": jnp.array([[0.4]]), "rho": jnp.array([[0.3]])}
    s = float(imagine.sigma(q)[0, 0])
    u = jnp.linspace(-1.999, 1.999, 200001)
    z = jnp.arctanh(u / 2.0)
    logp = -(z - 0.4) ** 2 / (2 * s**2) - jnp.log(1 - jnp.tanh(z) ** 2)
    np.testing.assert_allclose(imagine.act_mode(q, 2.0)[0], u[jnp.argmax(logp)], atol=1e-4)


def test_plan_reduces_free_energy():
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    q, Fs = jax.jit(lambda k: imagine.plan(m, p, task, imagine.init_q(20, 1, 3), X0, k, 150, 2.0))(
        jax.random.PRNGKey(0))
    assert Fs[-10:].mean() < Fs[:10].mean() - 1.0
    assert np.all(np.abs(imagine.act_mode(q, 2.0)) <= 2.0)


def test_shift_closed_loop_moves_mu_rho_K_together():
    q = {"mu": jnp.arange(4.0)[:, None], "rho": jnp.arange(4.0)[:, None] / 10,
         "K": jnp.arange(12.0).reshape(4, 1, 3) + 1, "xbar": jnp.arange(12.0).reshape(4, 3) / 7}
    s = imagine.shift(q)
    np.testing.assert_allclose(s["xbar"][:3], q["xbar"][1:])
    np.testing.assert_allclose(s["mu"][:3], q["mu"][1:])
    np.testing.assert_allclose(s["rho"][:3], q["rho"][1:])
    np.testing.assert_allclose(s["K"][:3], q["K"][1:])
    np.testing.assert_allclose(s["K"][-1], 0.0)
    np.testing.assert_allclose(s["mu"][-1], 0.0)
    np.testing.assert_allclose(s["rho"][-1], imagine.init_q(1, 1, 3)["rho"][0])


def test_recentre_keeps_the_policy():
    """recentre moves x̄ and μ together: the z-location μ + K (x − x̄) is unchanged for every x."""
    q = {"mu": jnp.array([[0.4], [-0.2]]), "rho": jnp.zeros((2, 1)),
         "K": jnp.array([[[2.0, -1.0, 0.5]], [[0.3, 0.1, -2.0]]]), "xbar": jnp.zeros((2, 3))}
    new = jnp.array([[1.0, 2.0, 3.0], [-0.5, 0.2, 0.7]])
    q2 = imagine.recentre(q, new)
    x = jnp.array([0.3, -0.7, 1.1])
    loc = lambda q, t: q["mu"][t] + q["K"][t] @ (x - q["xbar"][t])  # noqa: E731
    for t in range(2):
        np.testing.assert_allclose(loc(q2, t), loc(q, t))
    np.testing.assert_allclose(q2["xbar"], new)


def test_closed_loop_warm_start_acts_with_old_policy_at_new_state():
    """At plan entry x̄_1 moves to the new belief mean with the policy fixed, so with zero optimisation steps the
    first action is the old feedback policy at the new state."""
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    q = imagine.init_q(3, 1, 3)
    q = {**q, "mu": jnp.full((3, 1), 0.2), "K": jnp.ones((3, 1, 3)) * 0.5,
         "xbar": jnp.array([[1.0, 0.0, 0.0]] * 3)}
    x0 = jnp.array([0.0, 1.0, 0.5])
    q2, _ = imagine.plan(m, p, task, q, x0, jax.random.PRNGKey(0), 0, 2.0, n_starts=1)
    np.testing.assert_allclose(q2["xbar"][0], x0)
    np.testing.assert_allclose(q2["mu"][0], 0.2 + 0.5 * (x0 - jnp.array([1.0, 0.0, 0.0])).sum())


def test_closed_loop_mode_at_belief_mean_ignores_K1():
    """The agent acts at x_0 = x̄_1, where the K_1 term vanishes: the mode is that of q(u_1) with location μ_1."""
    q = {"mu": jnp.array([[0.4]]), "rho": jnp.array([[0.3]]), "K": jnp.array([[[2.0, -1.0, 0.5]]]),
         "xbar": jnp.zeros((1, 3))}
    q_nok = {**q, "K": jnp.zeros_like(q["K"])}
    np.testing.assert_allclose(imagine.act_mode(q, 2.0), imagine.act_mode(q_nok, 2.0))


def test_closed_loop_centring_first_step_is_belief_mean():
    """x̄_1 = the belief mean: the first action of every trajectory is u_max tanh(μ_1 + K_1 (x_0 − x̄_1) + σ ε), so
    with a zero-variance belief K_1 has no effect."""
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    key = jax.random.PRNGKey(3)
    q = imagine.init_q(5, 1, 3)
    q = {**q, "xbar": q["xbar"].at[0].set(X0)}
    q2 = {**q, "K": q["K"].at[0].set(jnp.array([[5.0, 5.0, 5.0]]))}
    l1 = imagine.rollout(m, p, task, q, X0, key, 2.0, 8)
    l2 = imagine.rollout(m, p, task, q2, X0, key, 2.0, 8)
    np.testing.assert_allclose(l1, l2)
    assert l1.shape == (8, 5) and np.all(np.isfinite(l1))


def test_closed_loop_plan_smoke():
    """Gradient descent on F_EFE over (μ, ρ, K): F decreases, the gains move off zero, the mode is in the box, and
    the free energy is the expected cost plus the uniform-prior constant."""
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    q, Fs = jax.jit(lambda k: imagine.plan(m, p, task, imagine.init_q(20, 1, 3), X0, k, 150, 2.0,
                                           x0_var=jnp.full(3, 1e-3)))(jax.random.PRNGKey(0))
    assert Fs[-10:].mean() < Fs[:10].mean() - 1.0
    assert np.abs(np.asarray(q["K"])).max() > 1e-2
    assert np.all(np.abs(imagine.act_mode(q, 2.0)) <= 2.0)
    np.testing.assert_allclose(q["xbar"][0], X0)
    key = jax.random.PRNGKey(1)
    ls = imagine.rollout(m, p, task, q, X0, key, 2.0, 8)
    F = imagine.free_energy(m, p, task, q, X0, key, 2.0, n_mc=8)
    np.testing.assert_allclose(F, ls.sum(1).mean() + 20 * np.log(4.0))


def test_plan_n_starts_returns_the_lowest_crn_candidate():
    """n_starts=2: candidate 0 = Adam from the warm q (key), candidate 1 = Adam from init_q (fold_in(key, 1)); the
    one with the lower common-random-number F estimate is returned."""
    m, p = _pendulum_model()
    task = envs.swingup_task("dense")
    key, T = jax.random.PRNGKey(3), 15
    warm = {**imagine.init_q(T, 1, 3), "mu": jnp.full((T, 1), 6.0)}   # a saturated corner
    kw = dict(n_mc=8, terms=("pref",))
    q2, F2 = imagine.plan(m, p, task, warm, X0, key, 5, 2.0, n_starts=2, n_select=64, **kw)
    qa, Fa = imagine.plan(m, p, task, warm, X0, key, 5, 2.0, n_starts=1, **kw)
    qb, Fb = imagine.plan(m, p, task, imagine.init_q(T, 1, 3), X0, jax.random.fold_in(key, 1), 5, 2.0,
                          n_starts=1, **kw)
    ks = jax.random.fold_in(key, 2**20 + 1)
    fa, fb = (imagine.free_energy(m, p, task, q, X0, ks, 2.0, 64, ("pref",)) for q in (qa, qb))
    best, Fbest = (qb, Fb) if fb < fa else (qa, Fa)
    for k in best:
        np.testing.assert_allclose(q2[k], best[k], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(F2, Fbest, rtol=1e-6)


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="tolerance set for float64")
@pytest.mark.parametrize("terms", [ALL_TERMS, ("pref",), beta_terms(0.3)])
def test_fused_rollout_matches_reference(terms):
    """The fused rollout (fast=True) equals the reference path through objective.step_cost (fast=False): costs,
    trajectories and the gradient of F with respect to q(u)."""
    m, p = _pendulum_model()
    task = envs.swingup_task("sparse")
    k = jax.random.split(jax.random.PRNGKey(7), 4)
    T = 12
    q = {"mu": 0.5 * jax.random.normal(k[0], (T, 1)), "rho": 0.3 * jax.random.normal(k[1], (T, 1)),
         "K": 0.5 * jax.random.normal(k[2], (T, 1, 3)), "xbar": 0.1 * jax.random.normal(k[3], (T, 3))}
    args = (m, p, task, q, X0, jax.random.PRNGKey(8), 2.0, 16, terms, jnp.full(3, 1e-2))
    la, ta = imagine.rollout(*args, full=True, fast=True)
    lb, tb = imagine.rollout(*args, full=True, fast=False)
    np.testing.assert_allclose(la, lb, rtol=1e-10, atol=1e-10)
    for a, b in zip(ta, tb):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    F = lambda qq, fast: imagine.free_energy(m, p, task, qq, X0, jax.random.PRNGKey(8), 2.0, 16, terms,  # noqa: E731
                                             jnp.full(3, 1e-2), fast=fast)
    ga, gb = jax.grad(F)(q, True), jax.grad(F)(q, False)
    for kk in ("mu", "rho", "K"):
        np.testing.assert_allclose(ga[kk], gb[kk], rtol=1e-8, atol=1e-10)

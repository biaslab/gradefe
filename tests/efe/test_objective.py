import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401  (x64)
from gradefe.efe import envs
from gradefe.efe.objective import step_cost, step_terms
from gradefe.efe.world import BLLWorldModel, chol

L2PE = np.log(2 * np.pi * np.e)


def _model_with_posterior(key, n=40):
    m = BLLWorldModel(3, 1, 3, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1, alpha=1.0)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    p = m.init(k1)
    p["log_sy"] = jnp.log(jnp.array([0.05, 0.2, 0.1]))
    X = jax.random.normal(k2, (n, 3))
    U = jax.random.normal(k3, (n, 1))
    Xn = X + 0.1 * jnp.sin(X) + 0.1 * jax.random.normal(k4, (n, 3))
    Y = jnp.tanh(X) + 0.05 * jax.random.normal(k5, (n, 3))
    return m, m.conjugate_refresh(p, X, U, Xn, X, Y)


def test_step_cost_hand_computed():
    m, p = _model_with_posterior(jax.random.PRNGKey(0))
    task = envs.swingup_task("dense")
    xp, u = jnp.array([0.6, 0.8, 1.0]), jnp.array([0.5])
    x, y = jnp.array([0.0, 1.0, 2.0]), jnp.array([0.1, 0.9, 0.3])
    pref = -(3.0 * (0.1 - 1.0) - 0.3**2 / (2 * 0.25))
    f = np.asarray(m.phi(p, xp, u))
    qd = np.sum((f @ np.asarray(chol(p["dyn"]["L"]))) ** 2)
    Sx = np.asarray(m.Sigma_x(p))
    dyn = -(0.5 * (3 * L2PE + np.linalg.slogdet(Sx)[1]) + 1.5 * np.log1p(qd))
    s2 = np.exp(2 * np.asarray(p["log_sy"]))
    hc = 0.5 * np.sum(L2PE + np.log(s2))
    g = np.asarray(m.psi(p, x))
    qo = np.sum((g @ np.asarray(chol(p["obs"]["L"]))) ** 2)
    hm = 0.5 * np.sum(L2PE + np.log(s2 + qo))
    np.testing.assert_allclose(step_cost(m, p, task, xp, u, x, y), pref + dyn + 2 * hc - hm, rtol=1e-10)
    np.testing.assert_allclose(step_cost(m, p, task, xp, u, x, y, terms=("pref",)), pref, rtol=1e-12)
    np.testing.assert_allclose(step_cost(m, p, task, xp, u, x, y, terms=("dyn", "nov")), dyn + hc - hm, rtol=1e-10)
    t = step_terms(m, p, task, xp, u, x, y)
    assert float(t["nov"]) < 0           # −(information gain about θ_obs)

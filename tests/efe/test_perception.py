import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401  (x64)
from gradefe.efe import perception as P
from gradefe.efe.world import BLLWorldModel

A = 0.97 * np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
B = np.array([[0.0], [0.2]])
C = np.array([[1.0, 0.5], [-0.3, 1.0]])
Q = 0.1**2 * np.eye(2)
R = np.diag([0.1, 0.2]) ** 2


def lgssm(key, N, T):
    """N sequences of a linear-Gaussian state-space model: y [N, T+1, 2], u [N, T, 1]."""
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    x = rng.normal(size=(N, 2))
    u = rng.normal(size=(N, T, 1))
    ys = [x @ C.T + rng.normal(size=(N, 2)) @ np.sqrt(R)]
    for t in range(T):
        x = x @ A.T + u[:, t] @ B.T + rng.normal(size=(N, 2)) @ np.sqrt(Q)
        ys.append(x @ C.T + rng.normal(size=(N, 2)) @ np.sqrt(R))
    return {"y": jnp.asarray(np.stack(ys, 1)), "u": jnp.asarray(u)}


def test_filter_shapes_and_mc_consistency():
    data = lgssm(jax.random.PRNGKey(3), 2, 10)
    m = BLLWorldModel(2, 1, 2, k_phi=4, k_psi=4, hidden=8)
    p, e = m.init(jax.random.PRNGKey(0)), P.enc_init(m, jax.random.PRNGKey(1), hidden=8)
    mu, v = P.filter(m, p, e, data["y"][0], data["u"][0])
    assert mu.shape == (11, 2) and v.shape == (11, 2) and np.all(v > 0)
    mc, vc = P.filter(m, p, e, data["y"][0], data["u"][0], key=jax.random.PRNGKey(2), n=4000)
    np.testing.assert_allclose(mc[0], mu[0], atol=5 * np.sqrt(v[0].max() / 4000))
    np.testing.assert_allclose(vc[0], v[0], rtol=0.1)


def test_elbo_kl_scaling_and_grad():
    data = lgssm(jax.random.PRNGKey(4), 4, 8)
    m = BLLWorldModel(2, 1, 2, k_phi=4, k_psi=4, hidden=8)
    p, e = m.init(jax.random.PRNGKey(0)), P.enc_init(m, jax.random.PRNGKey(1), hidden=8)
    p["dyn"]["M"] = p["dyn"]["M"] + 0.3
    k = jax.random.PRNGKey(2)
    l1 = P.loss_fn(m, p, e, data["y"], data["u"], k, n_trans=32)
    l2 = P.loss_fn(m, p, e, data["y"], data["u"], k, n_trans=64)
    np.testing.assert_allclose(l1 - l2, m.kl(p) * (1 / 32 - 1 / 64), rtol=1e-8)
    g = jax.grad(lambda pe: P.loss_fn(m, pe[0], pe[1], data["y"], data["u"], k, 32))((p, e))
    assert all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(g))


def test_regauge_maps_encoder_and_model_together():
    """Shifting the filter's latent log-scale by log c maps its means by c and its variances by c²."""
    data = lgssm(jax.random.PRNGKey(5), 1, 6)
    m = BLLWorldModel(2, 1, 2, k_phi=4, k_psi=4, hidden=8)
    p, e = m.init(jax.random.PRNGKey(0)), P.enc_init(m, jax.random.PRNGKey(1), hidden=8)
    c = 1.9
    e2 = {**e, "lc": e["lc"] + jnp.log(c)}
    mu, v = P.filter(m, p, e, data["y"][0], data["u"][0])
    mu2, v2 = P.filter(m, p, e2, data["y"][0], data["u"][0])
    np.testing.assert_allclose(mu2, c * mu, rtol=1e-9)
    np.testing.assert_allclose(v2, c**2 * v, rtol=1e-9)

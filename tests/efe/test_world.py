import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401  (x64)
from gradefe.efe.world import BLLWorldModel, chol, kl_mn


def _model_with_posterior(key, n=40):
    """A model whose q(W) is a genuine (non-prior) posterior from a few random transitions."""
    m = BLLWorldModel(3, 1, 2, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1, alpha=1.0)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    p = m.init(k1)
    p["log_sy"] = jnp.log(jnp.array([0.05, 0.2]))
    X = jax.random.normal(k2, (n, 3))
    U = jax.random.normal(k3, (n, 1))
    Xn = X + 0.1 * jnp.sin(X) + 0.1 * jax.random.normal(k4, (n, 3))
    Y = jnp.stack([jnp.cos(X[:, 0]), X[:, 1]], 1) + 0.05 * jax.random.normal(k5, (n, 2))
    return m, m.conjugate_refresh(p, X, U, Xn, X, Y), (X, U, Xn, Y)


def _gauss_ent(C):
    d = C.shape[0]
    return 0.5 * (d * np.log(2 * np.pi * np.e) + np.linalg.slogdet(C)[1])


def test_closed_forms_match_monte_carlo():
    m, p, _ = _model_with_posterior(jax.random.PRNGKey(0))
    x = jnp.array([2.0, -1.5, 0.5])        # off the data so the epistemic part is visible
    u = jnp.array([1.0])
    n = 200_000
    ks = jax.random.split(jax.random.PRNGKey(1), n)

    def draw(k):
        kt, kx, ky = jax.random.split(k, 3)
        th = m.sample_theta(p, kt)
        return m.dyn_sample(p, th, x, u, kx), m.obs_sample(p, th, x, ky)

    xs, ys = map(np.asarray, jax.vmap(draw)(ks))
    # dynamics: mean, covariance (1 + φᵀSφ) Σ_x, entropy
    C = np.asarray(m.dyn_cov(p, x, u))
    np.testing.assert_allclose(xs.mean(0), m.dyn_mean(p, x, u), atol=5 * np.sqrt(np.max(np.diag(C)) / n))
    assert float(m.dyn_info_gain(p, x, u)) > 0.3          # epistemic part is visible here
    Cx = np.cov(xs.T)
    np.testing.assert_allclose(Cx, C, atol=0.02 * np.max(np.abs(C)))
    np.testing.assert_allclose(_gauss_ent(Cx), m.dyn_entropy(p, x, u), atol=0.02)
    # observation: marginal covariance and entropy
    Cy = np.cov(ys.T)
    mu, vy = m.decode_mean(p, x), m.obs_var(p, x)
    np.testing.assert_allclose(ys.mean(0), mu, atol=5 * np.sqrt(np.max(vy) / n))
    np.testing.assert_allclose(Cy, np.diag(vy), atol=0.02 * np.max(vy))
    np.testing.assert_allclose(_gauss_ent(Cy), m.obs_marg_entropy(p, x), atol=0.02)
    # conditional entropy: per-θ covariance of y is diag σ_y²
    th = m.sample_theta(p, jax.random.PRNGKey(2))
    yc = np.asarray(jax.vmap(lambda k: m.obs_sample(p, th, x, k))(ks[:100_000]))
    np.testing.assert_allclose(_gauss_ent(np.cov(yc.T)), m.obs_cond_entropy(p, x), atol=0.02)


def test_expected_loglik_matches_monte_carlo():
    m, p, (X, U, Xn, Y) = _model_with_posterior(jax.random.PRNGKey(3))
    ths = jax.vmap(lambda k: m.sample_theta(p, k))(jax.random.split(jax.random.PRNGKey(4), 100_000))
    x, u, xn, y = X[0] + 1.0, U[0], Xn[0], Y[0]
    Sig = m.Sigma_x(p)

    def ll(th):
        f, g = m.phi(p, x, u), m.psi(p, x)
        ry = y - g @ th[1]
        s2y = jnp.exp(2 * p["log_sy"])
        return (jax.scipy.stats.multivariate_normal.logpdf(xn, x + f @ th[0], Sig),
                jnp.sum(-0.5 * ry**2 / s2y - 0.5 * jnp.log(2 * jnp.pi * s2y)))

    ld, lo = jax.vmap(ll)(ths)
    np.testing.assert_allclose(ld.mean(), m.exp_loglik_dyn(p, x, u, xn), rtol=1e-2)
    np.testing.assert_allclose(lo.mean(), m.exp_loglik_obs(p, x, y), rtol=1e-2)


def test_kl_matches_formula():
    m, p, _ = _model_with_posterior(jax.random.PRNGKey(5))
    h = p["obs"]
    S = np.asarray(chol(h["L"]) @ chol(h["L"]).T)
    k = S.shape[0]
    kl = sum(0.5 * (m.alpha * np.trace(S) + m.alpha * mj @ mj - k - k * np.log(m.alpha)
                    - np.linalg.slogdet(S)[1]) for mj in np.asarray(h["M"]).T)
    np.testing.assert_allclose(kl_mn(h, m.alpha), kl, rtol=1e-8)
    assert abs(float(kl_mn(m.init(jax.random.PRNGKey(0))["obs"], m.alpha))) < 1e-9


def test_info_gain_nonneg_and_shrinks_with_data():
    m = BLLWorldModel(2, 1, 2, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1, alpha=1.0)
    p0 = m.init(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)

    def data(n, k):
        k1, k2, k3 = jax.random.split(k, 3)
        X = jax.random.normal(k1, (n, 2))
        U = jax.random.normal(k2, (n, 1))
        Y = jnp.tanh(X) + 0.1 * jax.random.normal(k3, (n, 2))
        return X, U, X + 0.1 * jnp.sin(X), Y

    small, big = data(20, key), data(400, jax.random.PRNGKey(2))
    ps = m.conjugate_refresh(p0, *small[:3], small[0], small[3])
    pb = m.conjugate_refresh(p0, *(jnp.concatenate([a, b]) for a, b in zip(small[:3], big[:3])),
                             jnp.concatenate([small[0], big[0]]), jnp.concatenate([small[3], big[3]]))
    Xq = jax.random.normal(jax.random.PRNGKey(3), (100, 2)) * 1.5
    Uq = jax.random.normal(jax.random.PRNGKey(4), (100, 1))
    for p in (p0, ps, pb):
        ig = jax.vmap(lambda x, u: m.dyn_info_gain(p, x, u))(Xq, Uq)
        nov = jax.vmap(lambda x: m.obs_marg_entropy(p, x) - m.obs_cond_entropy(p, x))(Xq)
        assert np.all(ig >= 0) and np.all(nov >= 0)
        np.testing.assert_allclose(
            ig, jax.vmap(lambda x, u: m.dyn_entropy(p, x, u))(Xq, Uq) - m.dyn_aleatoric_entropy(p), atol=1e-10)
        np.testing.assert_allclose(nov, jax.vmap(lambda x: m.obs_novelty(p, x))(Xq), atol=1e-10)
    ig = lambda p: jax.vmap(lambda x, u: m.dyn_info_gain(p, x, u))(Xq, Uq)  # noqa: E731
    nov = lambda p: jax.vmap(lambda x: m.obs_novelty(p, x))(Xq)  # noqa: E731
    assert np.all(ig(pb) <= ig(ps) + 1e-12) and np.all(ig(ps) <= ig(p0) + 1e-12)
    assert np.all(nov(pb) <= nov(ps) + 1e-12) and np.all(nov(ps) <= nov(p0) + 1e-12)
    assert ig(pb).mean() < 0.5 * ig(ps).mean()


def test_jit_grad_through_protocol():
    m, p, _ = _model_with_posterior(jax.random.PRNGKey(7))

    def f(x, k):
        th = m.sample_theta(p, k)
        xn = m.dyn_sample(p, th, x, jnp.array([0.3]), k)
        y = m.obs_sample(p, th, xn, k)
        return (jnp.sum(y) + m.dyn_entropy(p, x, jnp.array([0.3]))
                + m.obs_marg_entropy(p, xn) - m.obs_cond_entropy(p, xn))

    g = jax.jit(jax.grad(f))(jnp.ones(3), jax.random.PRNGKey(0))
    assert g.shape == (3,) and np.all(np.isfinite(g))

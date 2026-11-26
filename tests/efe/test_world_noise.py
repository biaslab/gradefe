"""Learned process noise: W_dyn ~ MN(M, S, Σ_x), prior MN(0, α⁻¹ I, Σ_x)."""
import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401  (x64)
from gradefe.efe import perception as P
from gradefe.efe.world import BLLWorldModel, chol, kl_mn_col, unchol


def _data(key, n=60, d=3):
    k2, k3, k4, k5, k6 = jax.random.split(key, 5)
    X = jax.random.normal(k2, (n, d))
    U = jax.random.normal(k3, (n, 1))
    Lt = jnp.array([[0.1, 0.0, 0.0], [0.05, 0.02, 0.0], [-0.03, 0.01, 0.2]])[:d, :d]
    Xn = X + 0.1 * jnp.sin(X) + jax.random.normal(k4, (n, d)) @ Lt.T
    Y = jnp.stack([jnp.cos(X[:, 0]), X[:, 1]], 1) + 0.05 * jax.random.normal(k5, (n, 2))
    return X, U, Xn, Y


def _model(key, n=60):
    m = BLLWorldModel(3, 1, 2, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1, alpha=1.0)
    p = m.init(key)
    X, U, Xn, Y = _data(jax.random.fold_in(key, 1), n)
    return m, m.conjugate_refresh(p, X, U, Xn, X, Y), (X, U, Xn, Y)


def _gauss_ent(C):
    return 0.5 * (C.shape[0] * np.log(2 * np.pi * np.e) + np.linalg.slogdet(C)[1])


def test_learned_noise_closed_forms_match_monte_carlo():
    m, p, _ = _model(jax.random.PRNGKey(0))
    Sig = np.asarray(m.Sigma_x(p))
    assert abs(Sig[0, 1]) > 1e-3                 # a genuinely full (non-isotropic) Σ_x
    x, u = jnp.array([2.0, -1.5, 0.5]), jnp.array([1.0])
    n = 200_000

    def draw(k):
        kt, kx = jax.random.split(k)
        return m.dyn_sample(p, m.sample_theta(p, kt), x, u, kx)

    xs = np.asarray(jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(1), n)))
    C = np.asarray(m.dyn_cov(p, x, u))
    q = float(m.dyn_info_gain(p, x, u))
    assert q > 0.3                               # epistemic part is visible here
    np.testing.assert_allclose(xs.mean(0), m.dyn_mean(p, x, u), atol=5 * np.sqrt(np.max(np.diag(C)) / n))
    np.testing.assert_allclose(np.cov(xs.T), C, atol=0.02 * np.max(np.abs(C)))
    np.testing.assert_allclose(_gauss_ent(np.cov(xs.T)), m.dyn_entropy(p, x, u), atol=0.02)
    # entropy = aleatoric ½ log det 2πeΣ_x + (d/2) log(1 + φᵀSφ)
    np.testing.assert_allclose(m.dyn_aleatoric_entropy(p), _gauss_ent(Sig), rtol=1e-10)
    np.testing.assert_allclose(m.dyn_entropy(p, x, u) - m.dyn_aleatoric_entropy(p), q, rtol=1e-10)
    # per-θ conditional covariance is Σ_x
    th = m.sample_theta(p, jax.random.PRNGKey(2))
    xc = np.asarray(jax.vmap(lambda k: m.dyn_sample(p, th, x, u, k))(jax.random.split(jax.random.PRNGKey(3), n)))
    np.testing.assert_allclose(np.cov(xc.T), Sig, atol=0.02 * np.max(np.abs(Sig)))


def test_learned_noise_expected_loglik_and_kl():
    m, p, (X, U, Xn, _) = _model(jax.random.PRNGKey(3))
    ths = jax.vmap(lambda k: m.sample_theta(p, k))(jax.random.split(jax.random.PRNGKey(4), 200_000))
    x, u, xn = X[0] + 1.0, U[0], Xn[0]
    Sig = m.Sigma_x(p)
    ld = jax.vmap(lambda th: jax.scipy.stats.multivariate_normal.logpdf(
        xn, x + m.phi(p, x, u) @ th[0], Sig))(ths)
    np.testing.assert_allclose(ld.mean(), m.exp_loglik_dyn(p, x, u, xn), rtol=5e-3)
    # KL against the vec(W) Gaussian: cov(vec_col W) = Σ_x ⊗ S, prior Σ_x ⊗ α⁻¹ I
    h = p["dyn"]
    S = np.asarray(chol(h["L"]) @ chol(h["L"]).T)
    k = S.shape[0]
    Sx = np.asarray(Sig)
    C1, C0 = np.kron(Sx, S), np.kron(Sx, np.eye(k) / m.alpha)
    mu = np.asarray(h["M"]).T.reshape(-1)
    kl = 0.5 * (np.trace(np.linalg.solve(C0, C1)) + mu @ np.linalg.solve(C0, mu) - len(mu)
                + np.linalg.slogdet(C0)[1] - np.linalg.slogdet(C1)[1])
    np.testing.assert_allclose(kl_mn_col(h, m.alpha, m.Lx(p)), kl, rtol=1e-8)
    p0 = m.init(jax.random.PRNGKey(0))
    assert abs(float(kl_mn_col(p0["dyn"], m.alpha, m.Lx(p0)))) < 1e-9


def test_learned_noise_refresh_is_exact():
    """Closed form, and the ELBO's gradient with respect to (M, S, Σ_x) vanishes at the refreshed point."""
    m, p, (X, U, Xn, Y) = _model(jax.random.PRNGKey(6))
    F = np.asarray(jax.vmap(lambda x, u: m.phi(p, x, u))(X, U))
    D = np.asarray(Xn - X)
    S = np.linalg.inv(m.alpha * np.eye(F.shape[1]) + F.T @ F)
    M = S @ F.T @ D
    R = D - F @ M
    Sig = (R.T @ R + m.alpha * M.T @ M) / len(X)
    L = np.asarray(chol(p["dyn"]["L"]))
    np.testing.assert_allclose(L @ L.T, S, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(p["dyn"]["M"], M, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(m.Sigma_x(p), Sig, rtol=1e-6, atol=1e-12)

    def elbo(dp):
        q = {**p, "dyn": {"M": dp["M"], "L": dp["L"]}, "Lx": dp["Lx"]}
        ll = jax.vmap(lambda x, u, xn: m.exp_loglik_dyn(q, x, u, xn))(X, U, Xn).sum()
        return ll - kl_mn_col(q["dyn"], m.alpha, m.Lx(q))

    dp = {"M": p["dyn"]["M"], "L": p["dyn"]["L"], "Lx": p["Lx"]}
    g = jax.grad(elbo)(dp)
    for kk in ("M", "Lx"):
        assert np.max(np.abs(g[kk])) < 1e-6, (kk, np.max(np.abs(g[kk])))
    assert np.max(np.abs(np.tril(g["L"]))) < 1e-6
    # and it is a maximum: random perturbations lower the ELBO
    e0 = elbo(dp)
    for i in range(5):
        pert = jax.tree_util.tree_map(lambda a: a + 1e-2 * jax.random.normal(jax.random.PRNGKey(i), a.shape), dp)
        pert["L"], pert["Lx"] = jnp.tril(pert["L"]), jnp.tril(pert["Lx"])
        assert elbo(pert) < e0


class _Charted(BLLWorldModel):
    """The same model family seen through the affine chart x' = A x + b (features composed with the inverse
    chart)."""

    def __init__(self, base, A, b):
        self.__dict__.update(base.__dict__)
        self.A, self.Ai, self.b = A, jnp.linalg.inv(A), b

    def phi(self, params, x, u):
        return super().phi(params, self.Ai @ (x - self.b), u)

    def psi(self, params, x):
        return super().psi(params, self.Ai @ (x - self.b))


def test_info_gain_affine_chart_invariance_and_refresh_equivariance():
    m, p, (X, U, Xn, Y) = _model(jax.random.PRNGKey(8))
    A = jax.random.normal(jax.random.PRNGKey(9), (3, 3)) + 2 * jnp.eye(3)
    b = jnp.array([0.7, -2.0, 3.0])
    mc = _Charted(m, A, b)
    ch = lambda Z: Z @ A.T + b  # noqa: E731
    pc = mc.conjugate_refresh(p, ch(X), U, ch(Xn), ch(X), Y)       # same features, chart-mapped data
    np.testing.assert_allclose(pc["dyn"]["M"], p["dyn"]["M"] @ A.T, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(chol(pc["dyn"]["L"]), chol(p["dyn"]["L"]), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(mc.Sigma_x(pc), A @ m.Sigma_x(p) @ A.T, rtol=1e-6, atol=1e-10)
    Xq = jax.random.normal(jax.random.PRNGKey(10), (50, 3)) * 1.5
    Uq = jax.random.normal(jax.random.PRNGKey(11), (50, 1))
    ig = jax.vmap(lambda x, u: m.dyn_info_gain(p, x, u))(Xq, Uq)
    igc = jax.vmap(lambda x, u: mc.dyn_info_gain(pc, x, u))(ch(Xq), Uq)
    np.testing.assert_allclose(igc, ig, rtol=1e-6)
    assert ig.min() > 0
    # the predictive is the push-forward: mean A μ + b, covariance A C Aᵀ
    x, u = Xq[0], Uq[0]
    np.testing.assert_allclose(mc.dyn_mean(pc, ch(x[None])[0], u), A @ m.dyn_mean(p, x, u) + b, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(mc.dyn_cov(pc, ch(x[None])[0], u), A @ m.dyn_cov(p, x, u) @ A.T, rtol=1e-6, atol=1e-10)


def _scale_chart(m, p, enc, c):
    """The same model and filter in the chart x' = c·x: Σ_x → c² Σ_x, q(W_dyn) = MN(cM, S, c²Σ_x), and the latent
    log-scales of the features and of the filter shifted by log c."""
    p2 = {**p, "lc": p["lc"] + jnp.log(c), "Lx": unchol(m.Lx(p) * c),
          "dyn": {"M": p["dyn"]["M"] * c, "L": p["dyn"]["L"]}}
    return p2, {**enc, "lc": enc["lc"] + jnp.log(c)}


def test_learned_noise_elbo_scale_gauge_only_through_p_x0():
    """The sequence ELBO changes under x' = c·x (model and filter) only through log p(x_0) = log N(x_0; 0, I)."""
    m, p, _ = _model(jax.random.PRNGKey(12))
    enc = P.enc_init(m, jax.random.PRNGKey(13), hidden=8)
    y = jax.random.normal(jax.random.PRNGKey(14), (11, 2))
    u = jax.random.normal(jax.random.PRNGKey(15), (10, 1))
    k = jax.random.PRNGKey(16)
    c = 2.3
    p2, e2 = _scale_chart(m, p, enc, c)
    x0 = P.sample_paths(m, p, enc, y, u, k)[0]   # sample_paths and seq_elbo draw x_0 with the same key split
    lp0 = lambda x: -0.5 * jnp.sum(x**2)  # noqa: E731
    d_elbo = P.seq_elbo(m, p2, e2, y, u, k) - P.seq_elbo(m, p, enc, y, u, k)
    np.testing.assert_allclose(d_elbo, lp0(c * x0) - lp0(x0) + m.d_x * jnp.log(c), rtol=1e-8)
    np.testing.assert_allclose(m.kl(p2), m.kl(p), rtol=1e-8)
    xq, uq = jnp.array([0.3, -0.2, 0.9]), jnp.array([0.4])
    np.testing.assert_allclose(m.dyn_info_gain(p2, c * xq, uq), m.dyn_info_gain(p, xq, uq), rtol=1e-10)

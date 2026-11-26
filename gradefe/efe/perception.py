"""Amortised filter, sequence ELBO and the exact q(θ) update.

    q(x_0 | y_0)               = N(m_0(y_0), diag v_0(y_0))
    q(x_t | x_{t−1}, u_t, y_t) = N(x_{t−1} + Δ(x_{t−1}, u_t, y_t), diag v(x_{t−1}, u_t, y_t))
    p(x_0)                     = N(0, I)

The filter networks do not share parameters with the world model, so q(x) and q(θ) are separate factors and
`refresh` is an exact coordinate-ascent step on q(θ).

    ELBO = Σ_t E log p(y_t | x_t) + log p(x_0) + Σ_t E log p(x_t | x_{t−1}, u_t) + Σ_t H[q(x_t | ·)]
           − (B·T / N_trans) KL(q(θ) ‖ p(θ))       (per minibatch of B sequences of T transitions)

with closed-form expectations over q(θ) and one reparameterised latent path per sequence.
dataset = {"y": [N, T+1, d_y], "u": [N, T, d_u]}.
"""
import jax
import jax.numpy as jnp

from .nn import mlp_apply, mlp_init


def enc_init(model, key, hidden=64, depth=2):
    """Filter networks. They work in the scaled latent space x̃ = x·e^{−lc}, with their own learned `lc`."""
    k1, k2 = jax.random.split(key)
    h = [hidden] * depth
    p0 = mlp_init(k1, [model.d_y, *h, 2 * model.d_x])
    pt = mlp_init(k2, [model.d_x + model.d_u + model.d_y, *h, 2 * model.d_x], scale=0.1)
    return {"e0": p0, "et": pt, "lc": jnp.zeros(())}


def _split(o, lc):
    m, r = jnp.split(o, 2)
    return m * jnp.exp(lc), (jax.nn.softplus(r) + 1e-8) * jnp.exp(2 * lc)


def enc0(enc, y):
    """Mean and variance of q(x_0 | y_0)."""
    return _split(mlp_apply(enc["e0"], y), enc["lc"])


def enct(enc, x, u, y):
    """Mean and variance of q(x_t | x_{t−1} = x, u_t = u, y_t = y)."""
    d, v = _split(mlp_apply(enc["et"], jnp.concatenate([x * jnp.exp(-enc["lc"]), u, y])), enc["lc"])
    return x + d, v


def _gauss_ent(v):
    return 0.5 * jnp.sum(jnp.log(2 * jnp.pi * jnp.e * v))


def seq_elbo(model, params, enc, y, u, key):
    """Single-sample ELBO of one sequence without the KL of q(θ). y [T+1, d_y], u [T, d_u]."""
    k0, ks = jax.random.split(key)
    m, v = enc0(enc, y[0])
    x0 = m + jnp.sqrt(v) * jax.random.normal(k0, m.shape)
    e0 = (model.exp_loglik_obs(params, x0, y[0]) + _gauss_ent(v)
          - 0.5 * jnp.sum(x0**2) - 0.5 * model.d_x * jnp.log(2 * jnp.pi))

    def step(x, inp):
        ut, yt, k = inp
        m, v = enct(enc, x, ut, yt)
        xn = m + jnp.sqrt(v) * jax.random.normal(k, m.shape)
        e = (model.exp_loglik_obs(params, xn, yt) + model.exp_loglik_dyn(params, x, ut, xn)
             + _gauss_ent(v))
        return xn, e

    _, es = jax.lax.scan(step, x0, (u, y[1:], jax.random.split(ks, u.shape[0])))
    return e0 + jnp.sum(es)


def loss_fn(model, params, enc, yb, ub, key, n_trans, mask=None):
    """Negative minibatch ELBO per transition. mask [B] in {0, 1} drops padded sequences."""
    B, T = ub.shape[:2]
    el = jax.vmap(lambda y, u, k: seq_elbo(model, params, enc, y, u, k))(yb, ub, jax.random.split(key, B))
    if mask is not None:
        el, B = el * mask, jnp.sum(mask)
    return -(jnp.sum(el) - (B * T / n_trans) * model.kl(params)) / (B * T)


def sample_paths(model, params, enc, y, u, key):
    """One latent path from the filter, x_{0:T} given y_{0:T} and u_{1:T}. Returns [T+1, d_x]."""
    k0, ks = jax.random.split(key)
    m, v = enc0(enc, y[0])
    x0 = m + jnp.sqrt(v) * jax.random.normal(k0, m.shape)

    def step(x, inp):
        ut, yt, k = inp
        m, v = enct(enc, x, ut, yt)
        xn = m + jnp.sqrt(v) * jax.random.normal(k, m.shape)
        return xn, xn

    _, xs = jax.lax.scan(step, x0, (u, y[1:], jax.random.split(ks, u.shape[0])))
    return jnp.concatenate([x0[None], xs])


def filter(model, params, enc, y_seq, u_seq, key=None, n=64):
    """Filtering means and variances [T+1, d_x] given y_{0:t} and u_{1:t}.

    key=None propagates the filter mean (the variances are the conditional variances of the filter); with a key,
    Monte Carlo moments of the filtering marginals from n sample paths."""
    if key is None:
        m, v = enc0(enc, y_seq[0])

        def step(x, inp):
            m, v = enct(enc, x, *inp)
            return m, (m, v)

        _, (ms, vs) = jax.lax.scan(step, m, (u_seq, y_seq[1:]))
        return jnp.concatenate([m[None], ms]), jnp.concatenate([v[None], vs])
    xs = jax.vmap(lambda k: sample_paths(model, params, enc, y_seq, u_seq, k))(jax.random.split(key, n))
    return xs.mean(0), xs.var(0)


def refresh(model, params, enc, dataset, key, n=4, update_sy=True, mask=None):
    """Exact q(θ), Σ_x and σ_y given q(x) and the features, from n filter sample paths per sequence.
    mask [N] in {0, 1} drops padded sequences."""
    y, u = dataset["y"], dataset["u"]
    N, T = u.shape[:2]

    def paths(k):
        _, kp = jax.random.split(k)
        return jax.vmap(lambda yy, uu, kk: sample_paths(model, params, enc, yy, uu, kk))(
            y, u, jax.random.split(kp, N))

    xs = jax.vmap(paths)(jax.random.split(key, n))                       # [n, N, T+1, d_x]
    rep = lambda a: jnp.broadcast_to(a, (n, *a.shape))
    flat = lambda a: a.reshape(-1, a.shape[-1])
    md = mo = None
    if mask is not None:
        md = jnp.broadcast_to(mask[None, :, None], (n, N, T)).reshape(-1)
        mo = jnp.broadcast_to(mask[None, :, None], (n, N, T + 1)).reshape(-1)
    return model.conjugate_refresh(params, flat(xs[:, :, :-1]), flat(rep(u)), flat(xs[:, :, 1:]),
                                   flat(xs), flat(rep(y)), weight=1.0 / n, update_sy=update_sy,
                                   mask_dyn=md, mask_obs=mo)

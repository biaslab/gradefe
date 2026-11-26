"""Probabilistic ensemble (PE) of Gaussian MLPs, as in PETS (Chua et al. 2018) and MBPO (Janner et al. 2019).

Faithful to kchua/handful-of-trials dmbrl/modeling/models/BNN.py (MBPO's mbpo/models/bnn.py is the same):
- B members, swish hidden layers, output = (mean, log-variance) of the target (Δy = y' − y).
- weights ~ truncated normal (±2σ), σ = 1 / (2 √fan_in); biases 0 (dmbrl/modeling/layers/FC.py).
- inputs standardised by the training inputs' mean/std (TensorStandardScaler; std < 1e-12 → 1).
- learned variance bounds: max_logvar (init 0.5) and min_logvar (init −10), shared across members,
      logvar = max − softplus(max − raw);  logvar = min + softplus(logvar − min).
- loss = Σ_members [ mean((μ − t)² e^{−logvar}) + mean(logvar) ] + 0.01 Σ max_logvar − 0.01 Σ min_logvar
         + Σ_layers wd_l · ‖W_l‖² / 2   (tf.nn.l2_loss).
- training: per-member bootstrap indices randint(N, [B, N]), rows reshuffled after every epoch, Adam.
"""
from functools import partial

import jax
import jax.numpy as jnp
import optax


def swish(x):
    return x * jax.nn.sigmoid(x)


class PE:
    def __init__(self, d_in, d_out, n_nets, hidden, wd, lr):
        assert len(wd) == len(hidden) + 1
        self.d_in, self.d_out, self.B = d_in, d_out, n_nets
        self.dims = [d_in] + list(hidden) + [2 * d_out]
        self.wd = tuple(wd)
        self.opt = optax.adam(lr)

    def init(self, key):
        W, b = [], []
        for a, c in zip(self.dims[:-1], self.dims[1:]):
            key, k = jax.random.split(key)
            W.append(jax.random.truncated_normal(k, -2.0, 2.0, (self.B, a, c)) / (2.0 * jnp.sqrt(a)))
            b.append(jnp.zeros((self.B, 1, c)))
        p = {"W": W, "b": b, "max_lv": 0.5 * jnp.ones(self.d_out), "min_lv": -10.0 * jnp.ones(self.d_out)}
        return p, self.opt.init(p)

    @staticmethod
    def fit_scaler(X, n):
        """Mean/std over the first n rows of X (padded array)."""
        m = (jnp.arange(X.shape[0]) < n)[:, None]
        mu = jnp.sum(jnp.where(m, X, 0.0), 0) / n
        sd = jnp.sqrt(jnp.sum(jnp.where(m, (X - mu) ** 2, 0.0), 0) / n)
        return {"mu": mu, "sd": jnp.where(sd < 1e-12, 1.0, sd)}

    def forward(self, p, sc, x):
        """x [B, N, d_in] (raw) -> mean, logvar [B, N, d_out]."""
        h = (x - sc["mu"]) / sc["sd"]
        n = len(p["W"])
        for i in range(n):
            h = jnp.einsum("bni,bio->bno", h, p["W"][i]) + p["b"][i]
            if i < n - 1:
                h = swish(h)
        mean, lv = h[..., :self.d_out], h[..., self.d_out:]
        lv = p["max_lv"] - jax.nn.softplus(p["max_lv"] - lv)
        lv = p["min_lv"] + jax.nn.softplus(lv - p["min_lv"])
        return mean, lv

    def loss(self, p, sc, X, T):
        mean, lv = self.forward(p, sc, X)
        nll = jnp.sum(jnp.mean((mean - T) ** 2 * jnp.exp(-lv), (1, 2)) + jnp.mean(lv, (1, 2)))
        bounds = 0.01 * jnp.sum(p["max_lv"]) - 0.01 * jnp.sum(p["min_lv"])
        decay = sum(w * 0.5 * jnp.sum(W ** 2) for w, W in zip(self.wd, p["W"]))
        return nll + bounds + decay

    def mse(self, p, sc, X, T):
        """Per-member MSE of the mean (BNN.mse_loss), X/T [B, N, ·] or [N, ·] (broadcast)."""
        if X.ndim == 2:
            X, T = jnp.broadcast_to(X, (self.B,) + X.shape), jnp.broadcast_to(T, (self.B,) + T.shape)
        mean, _ = self.forward(p, sc, X)
        return jnp.mean((mean - T) ** 2, (1, 2))

    def boot_idxs(self, key, n, width):
        """Bootstrap indices randint(n, [B, width]) (width ≥ n + batch; only the first n columns are used per epoch)."""
        return jax.random.randint(key, (self.B, width), 0, n)

    @partial(jax.jit, static_argnums=(0, 8))
    def epoch(self, p, opt_state, sc, X, T, n, idxs, batch, key):
        """One epoch over the first n bootstrap columns in minibatches of `batch`, then shuffle the rows
        (BNN.train). X, T are padded to a fixed size; idxs [B, width]."""
        nb = (n + batch - 1) // batch

        def body(i, c):
            p, o = c
            bi = jax.lax.dynamic_slice(idxs, (0, i * batch), (self.B, batch))
            g = jax.grad(self.loss)(p, sc, X[bi], T[bi])
            upd, o = self.opt.update(g, o, p)
            return optax.apply_updates(p, upd), o

        p, opt_state = jax.lax.fori_loop(0, nb, body, (p, opt_state))
        # shuffle_rows on the n used columns; unused columns (≥ n) keep their place at the end
        r = jax.random.uniform(key, idxs.shape) + jnp.where(jnp.arange(idxs.shape[1]) < n, 0.0, 2.0)
        idxs = jnp.take_along_axis(idxs, jnp.argsort(r, axis=1), axis=1)
        return p, opt_state, idxs

    def sample_next(self, p, sc, y, u, key):
        """y [B, N, d_y], u [B, N, d_u] -> y' = y + μ + σ ε per member (TS: member b propagates its own rows)."""
        mean, lv = self.forward(p, sc, jnp.concatenate([y, u], -1))
        # optimization_barrier: same random numbers; it stops XLA from fusing the threefry generator into the
        # consumers and recomputing it (2.3x slower sampling step at d_y = 5, 6; scripts/archive/bl_profile_pets.py)
        eps = jax.lax.optimization_barrier(jax.random.normal(key, mean.shape))
        return y + mean + jnp.exp(0.5 * lv) * eps

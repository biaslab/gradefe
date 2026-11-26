"""SAC with automatic entropy tuning (Haarnoja et al. 2018, "Soft Actor-Critic Algorithms and Applications").

Settings and their source (rail-berkeley/softlearning, the authors' code; paper Table 1):
- policy and two Q networks: MLP (256, 256), ReLU, Keras glorot-uniform init, zero bias   variants.py (M = 256)
- tanh-squashed Gaussian policy, log-std clipped to [−20, 2]           softlearning/policies/gaussian_policy.py
- lr 3e-4 (policy, Q, α), Adam; batch 256; γ 0.99; τ 5e-3, target update every step;
  target entropy 'auto' = −dim(A); reward scale 1; log α initialised at 0               variants.py, sac.py
- Q loss 0.5·MSE to r + γ (min_j Q̄_j(s', a') − α log π(a'|s')), a' ~ π(·|s');
  policy loss E[α log π − min_j Q_j]; α loss −log α · sg(log π + target entropy)        algorithms/sac.py
- one gradient step per env step (train_every_n_steps 1, n_train_repeat 1), training starts when the pool
  holds min_pool_size = max_path_length samples (one episode); no uniform initial exploration (the
  untrained Gaussian policy acts from the start); replay pool 1e6 (larger than any run here).
Time-limit ends are not terminal (the tasks have no terminal states): the target always bootstraps.
Actions: the policy acts in [−1, 1]^d_u, the environment receives u_max · a.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .common import env_step, episode_keys, episode_metrics


class Config(NamedTuple):
    hidden: tuple = (256, 256)
    lr: float = 3e-4
    batch: int = 256
    gamma: float = 0.99
    tau: float = 5e-3
    target_entropy: float | None = None      # None -> −d_u ('auto')
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    n_train_repeat: int = 1


def mlp_init(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k = jax.random.split(key)
        lim = jnp.sqrt(6.0 / (a + b))
        ps.append((jax.random.uniform(k, (a, b), minval=-lim, maxval=lim), jnp.zeros(b)))
    return ps


def mlp(ps, x):
    for i, (W, b) in enumerate(ps):
        x = x @ W + b
        if i < len(ps) - 1:
            x = jax.nn.relu(x)
    return x


class SAC:
    def __init__(self, d_obs, d_act, cfg=Config()):
        self.d_obs, self.d_act, self.cfg = d_obs, d_act, cfg
        self.target_entropy = -float(d_act) if cfg.target_entropy is None else cfg.target_entropy
        self.opt = optax.adam(cfg.lr)

    def init(self, key):
        k1, k2, k3 = jax.random.split(key, 3)
        h = list(self.cfg.hidden)
        pi = mlp_init(k1, [self.d_obs] + h + [2 * self.d_act])
        q = [mlp_init(k, [self.d_obs + self.d_act] + h + [1]) for k in (k2, k3)]
        st = {"pi": pi, "q": q, "qt": jax.tree.map(lambda x: x, q), "log_alpha": jnp.zeros(())}
        st["opt_pi"], st["opt_q"], st["opt_a"] = self.opt.init(pi), self.opt.init(q), self.opt.init(st["log_alpha"])
        return st

    def _dist(self, pi, o):
        out = mlp(pi, o)
        mu, ls = out[..., :self.d_act], out[..., self.d_act:]
        return mu, jnp.clip(ls, self.cfg.log_std_min, self.cfg.log_std_max)

    def sample(self, pi, o, key):
        """a = tanh(μ + σ ε) and log π(a|o) with the tanh correction."""
        mu, ls = self._dist(pi, o)
        z = mu + jnp.exp(ls) * jax.random.normal(key, mu.shape)
        a = jnp.tanh(z)
        lp = jnp.sum(-0.5 * ((z - mu) / jnp.exp(ls)) ** 2 - ls - 0.5 * jnp.log(2 * jnp.pi), -1)
        lp = lp - jnp.sum(jnp.log(1.0 - a ** 2 + 1e-6), -1)
        return a, lp

    def q_all(self, q, o, a):
        x = jnp.concatenate([o, a], -1)
        return jnp.stack([mlp(qi, x)[..., 0] for qi in q])

    def update(self, st, batch, key):
        c = self.cfg
        o, a, r, o2 = batch
        k1, k2 = jax.random.split(key)
        alpha = jnp.exp(st["log_alpha"])
        a2, lp2 = self.sample(st["pi"], o2, k1)
        target = r + c.gamma * (jnp.min(self.q_all(st["qt"], o2, a2), 0) - alpha * lp2)
        target = jax.lax.stop_gradient(target)

        def q_loss(q):
            return jnp.sum(0.5 * jnp.mean((self.q_all(q, o, a) - target) ** 2, 1))

        gq = jax.grad(q_loss)(st["q"])
        uq, opt_q = self.opt.update(gq, st["opt_q"], st["q"])
        q = optax.apply_updates(st["q"], uq)

        def pi_loss(pi):
            an, lp = self.sample(pi, o, k2)
            return jnp.mean(alpha * lp - jnp.min(self.q_all(st["q"], o, an), 0)), lp

        (lpi, lp), gp = jax.value_and_grad(pi_loss, has_aux=True)(st["pi"])
        up, opt_pi = self.opt.update(gp, st["opt_pi"], st["pi"])
        pi = optax.apply_updates(st["pi"], up)

        ga = jax.grad(lambda la: -jnp.mean(la * jax.lax.stop_gradient(lp + self.target_entropy)))(st["log_alpha"])
        ua, opt_a = self.opt.update(ga, st["opt_a"], st["log_alpha"])
        log_alpha = optax.apply_updates(st["log_alpha"], ua)

        qt = jax.tree.map(lambda t, s: (1 - c.tau) * t + c.tau * s, st["qt"], q)
        return {"pi": pi, "q": q, "qt": qt, "log_alpha": log_alpha,
                "opt_pi": opt_pi, "opt_q": opt_q, "opt_a": opt_a}


class Buffer(NamedTuple):
    o: jax.Array
    a: jax.Array
    r: jax.Array
    o2: jax.Array
    n: jax.Array


def buf_init(cap, d_o, d_a):
    return Buffer(jnp.zeros((cap, d_o)), jnp.zeros((cap, d_a)), jnp.zeros(cap), jnp.zeros((cap, d_o)),
                  jnp.zeros((), jnp.int32))


def buf_add(b, o, a, r, o2):
    i = b.n % b.o.shape[0]
    return Buffer(b.o.at[i].set(o), b.a.at[i].set(a), b.r.at[i].set(r), b.o2.at[i].set(o2), b.n + 1)


def buf_sample(b, key, size):
    i = jax.random.randint(key, (size,), 0, jnp.minimum(b.n, b.o.shape[0]))
    return b.o[i], b.a[i], b.r[i], b.o2[i]


class SACRunner:
    """Standalone SAC on a Problem; one jitted scan per episode (act, step, store, update)."""

    def __init__(self, prob, cfg=Config(), max_episodes=200):
        self.prob, self.cfg = prob, cfg
        env = prob.env
        self.sac = SAC(env.d_y, env.d_u, cfg)
        self.cap = max(max_episodes * prob.ep_len, 1)
        self.min_pool = prob.ep_len                        # softlearning: min_pool_size = max_path_length
        self._ep = jax.jit(self._episode)

    def _episode(self, st, buf, k0, ky, kn):
        env, sac, c = self.prob.env, self.sac, self.cfg
        s = env.reset(k0)
        y = env.observe(s, ky)

        def body(carry, k):
            s, y, st, buf = carry
            ka, ke, ku = jax.random.split(k, 3)
            a, _ = sac.sample(st["pi"], y, ka)
            s2, y2, r = env_step(self.prob, s, y, env.u_max * a, ke)
            buf = buf_add(buf, y, a, r, y2)

            def train(st):
                def one(st, kk):
                    kb, kup = jax.random.split(kk)
                    return sac.update(st, buf_sample(buf, kb, c.batch), kup), None
                return jax.lax.scan(one, st, jax.random.split(ku, c.n_train_repeat))[0]

            st = jax.lax.cond(buf.n >= self.min_pool, train, lambda st: st, st)
            return (s2, y2, st, buf), (s2, env.u_max * a, r)

        (_, _, st, buf), (S, U, R) = jax.lax.scan(body, (s, y, st, buf), jax.random.split(kn, self.prob.ep_len))
        return st, buf, S, U, R

    def run(self, seed, episodes, log=print, log_every=1):
        import time
        env = self.prob.env
        st = self.sac.init(jax.random.PRNGKey(seed + 2000))
        buf = buf_init(self.cap, env.d_y, env.d_u)
        hist, traj = [], []
        for e in range(episodes):
            t0 = time.time()
            k0, ky, kn = episode_keys(seed, e)
            st, buf, S, U, R = self._ep(st, buf, k0, ky, kn)
            S, U, R = map(np.asarray, (S, U, R))
            row = episode_metrics(self.prob, S, R)
            row.update(episode=e, wall_s=time.time() - t0, env_steps=(e + 1) * self.prob.ep_len,
                       alpha=float(np.exp(st["log_alpha"])),
                       nan_ok=bool(np.isfinite(S).all() and np.isfinite(U).all()))
            hist.append(row)
            traj.append((S, U))
            if e % log_every == 0 or e == episodes - 1:
                log(f"sac ep{e} prim {row['primary']:.2f} ret {row['return']:.1f} succ {row['success']} "
                    f"alpha {row['alpha']:.3f} {row['wall_s']:.1f}s")
        return hist, traj

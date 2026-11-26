"""PETS (Chua, Calandra, McAllister, Levine 2018): probabilistic ensemble, trajectory sampling (TS∞) and CEM model
predictive control, with an optional ensemble-disagreement exploration bonus.

Settings and their source in the authors' code (kchua/handful-of-trials):
- ensemble of B = 5 probabilistic networks, TS∞ propagation, 20 particles               dmbrl/config/default.py
- CEM: population 400, 40 elites, 5 iterations, α 0.1, ε 0.001, horizon 25             dmbrl/config/cartpole.py,
                                                                                       dmbrl/optimizers/cem.py
- CEM sampling: truncated normal (±2σ) with var ← min(var, (mean − lb)²/4, (ub − mean)²/4); initial mean the previous
  solution shifted by one step (zero appended), initial variance (ub − lb)²/16; NaN costs → 1e6; cost = mean over
  particles of Σ_t cost(y_{t+1}); act with the first action                            dmbrl/controllers/MPC.py
- model: swish layers with weight decays (2.5e-4, 5e-4, 5e-4, 7.5e-4)                   dmbrl/config/pusher.py
  Departure: 3 hidden layers of 64 units, the size of the F_EFE agent's feature networks, instead of 3 × 500
  (cartpole.py), so that both agents have the same capacity per network.
- Adam, learning rate 1e-3, 5 epochs per training, batch 32, bootstrap; target Δy = y' − y; inputs (y, u).
- one random-action episode first, then training on all data after every episode; the model is never reinitialised.
Cost: −r(y_t, u_t, y_{t+1}) with the known reward function (here log p̂(y')).

Exploration bonus (beta > 0; Pathak, Gandhi, Gupta 2019; Sekar et al. 2020): the variance across the B members of
their predicted next-observation means, averaged over output dimensions,
    u_dis(y, u) = 1/d_y Σ_d Var_b[μ_b,d(y, u)] / s_d²,
with s_d the standard deviation of the training targets Δy_d, so the bonus has no units. CEM then minimises
    −mean over the TS∞ particles of Σ_t r_t  −  β · mean over bonus_n particles of Σ_t u_dis(y_t, u_t).
The bonus is evaluated at the simulated (y_t, u_t) of the first particle of members 0, ..., bonus_n − 1 of every
candidate, with the same particles and random numbers as PETS. β = 0 is PETS bit for bit.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .common import env_step, episode_keys, episode_metrics
from .ensemble import PE


class Config(NamedTuple):
    n_nets: int = 5
    hidden: tuple = (64, 64, 64)
    wd: tuple = (2.5e-4, 5e-4, 5e-4, 7.5e-4)
    lr: float = 1e-3
    epochs: int = 5
    batch: int = 32
    pop: int = 400
    elites: int = 40
    iters: int = 5
    alpha: float = 0.1
    eps: float = 1e-3
    H: int = 25
    npart: int = 20


class PETS:
    def __init__(self, prob, cfg=Config(), max_episodes=10, beta=0.0, bonus_n=None):
        self.prob, self.cfg = prob, cfg
        self.beta = float(beta)                    # weight of the exploration bonus; 0 = PETS
        self.bonus_n = cfg.n_nets if bonus_n is None else int(bonus_n)
        assert 1 <= self.bonus_n <= cfg.n_nets
        env = prob.env
        self.d_y, self.d_u, self.u_max = env.d_y, env.d_u, env.u_max
        self.pe = PE(self.d_y + self.d_u, self.d_y, cfg.n_nets, cfg.hidden, cfg.wd, cfg.lr)
        self.Nmax = max_episodes * prob.ep_len
        self._mpc_ep = jax.jit(self._episode_mpc)
        self._rand_ep = jax.jit(self._episode_random)

    # ------------------------------------------------------------- planning
    def bonus(self, p, sc, y, u):
        """Ensemble disagreement u_dis at inputs y [N, d_y], u [N, d_u] -> [N] (every member at every row)."""
        B = self.cfg.n_nets
        x = jnp.broadcast_to(jnp.concatenate([y, u], -1), (B,) + y.shape[:-1] + (y.shape[-1] + u.shape[-1],))
        mean, _ = self.pe.forward(p, sc, x)                          # [B, N, d_y]
        return jnp.mean(jnp.var(mean, axis=0) / sc["tsd"] ** 2, -1)

    def _costs(self, p, sc, y0, acs, key):
        """acs [pop, H, d_u] -> mean cost over npart TS∞ particles [pop]."""
        if self.beta != 0.0:
            return self._costs_bonus(p, sc, y0, acs, key)
        c, B = self.cfg, self.cfg.n_nets
        P = c.npart // B                                   # particles per member per candidate
        pop = acs.shape[0]
        y = jnp.broadcast_to(y0, (B, pop * P, self.d_y))
        a_all = jnp.repeat(acs, P, axis=0)                 # [pop*P, H, d_u], same rows for every member

        def step(carry, t):
            y, cost, k = carry
            k, ks = jax.random.split(k)
            u = jnp.broadcast_to(a_all[:, t], (B, pop * P, self.d_u))
            y2 = self.pe.sample_next(p, sc, y, u, ks)
            r = jax.vmap(jax.vmap(self.prob.reward))(y, u, y2)
            return (y2, cost - r, k), None

        (_, cost, _), _ = jax.lax.scan(step, (y, jnp.zeros((B, pop * P)), key), jnp.arange(c.H))
        cost = jnp.where(jnp.isnan(cost), 1e6, cost)
        return cost.reshape(B, pop, P).transpose(1, 0, 2).reshape(pop, c.npart).mean(1)

    def _costs_bonus(self, p, sc, y0, acs, key):
        """_costs − β · mean over bonus_n particles of Σ_t u_dis(y_t, u_t), with the same particles and random
        numbers as _costs."""
        c, B, nb = self.cfg, self.cfg.n_nets, self.bonus_n
        P = c.npart // B
        pop = acs.shape[0]
        y = jnp.broadcast_to(y0, (B, pop * P, self.d_y))
        a_all = jnp.repeat(acs, P, axis=0)

        def step(carry, t):
            y, cost, bonus, k = carry
            k, ks = jax.random.split(k)
            u = jnp.broadcast_to(a_all[:, t], (B, pop * P, self.d_u))
            y2 = self.pe.sample_next(p, sc, y, u, ks)
            r = jax.vmap(jax.vmap(self.prob.reward))(y, u, y2)
            yb = y[:nb].reshape(nb, pop, P, self.d_y)[:, :, 0].reshape(nb * pop, self.d_y)  # row = cand·P + p
            ub = jnp.broadcast_to(acs[:, t], (nb, pop, self.d_u)).reshape(nb * pop, self.d_u)
            bon = self.bonus(p, sc, yb, ub).reshape(nb, pop).mean(0)
            return (y2, cost - r, bonus + bon, k), None

        init = (y, jnp.zeros((B, pop * P)), jnp.zeros((pop,)), key)
        (_, cost, bonus, _), _ = jax.lax.scan(step, init, jnp.arange(c.H))
        cost = jnp.where(jnp.isnan(cost), 1e6, cost)
        cost = cost.reshape(B, pop, P).transpose(1, 0, 2).reshape(pop, c.npart).mean(1)
        return jnp.where(jnp.isnan(bonus), 1e6, cost - self.beta * bonus)

    def plan(self, p, sc, y, prev_sol, key):
        """CEM (dmbrl/optimizers/cem.py). prev_sol [H, d_u] -> (action [d_u], shifted solution)."""
        c = self.cfg
        lb, ub = -self.u_max, self.u_max
        var0 = jnp.full((c.H, self.d_u), (ub - lb) ** 2 / 16.0)

        def cond(s):
            t, _, var, _ = s
            return (t < c.iters) & (jnp.max(var) > c.eps)

        def body(s):
            t, mean, var, k = s
            k, k1, k2 = jax.random.split(k, 3)
            cvar = jnp.minimum(jnp.minimum(((mean - lb) / 2) ** 2, ((ub - mean) / 2) ** 2), var)
            samp = jax.random.truncated_normal(k1, -2.0, 2.0, (c.pop, c.H, self.d_u)) * jnp.sqrt(cvar) + mean
            cost = self._costs(p, sc, y, samp, k2)
            el = samp[jnp.argsort(cost)[:c.elites]]
            mean = c.alpha * mean + (1 - c.alpha) * el.mean(0)
            var = c.alpha * var + (1 - c.alpha) * el.var(0)
            return t + 1, mean, var, k

        _, sol, _, _ = jax.lax.while_loop(cond, body, (0, prev_sol, var0, key))
        return sol[0], jnp.concatenate([sol[1:], jnp.zeros((1, self.d_u))])

    # ------------------------------------------------------------- episodes
    def _reset(self, k0, ky):
        s = self.prob.env.reset(k0)
        return s, self.prob.env.observe(s, ky)

    def _episode_mpc(self, p, sc, k0, ky, kn):
        s, y = self._reset(k0, ky)

        def body(c, k):
            s, y, sol = c
            kp, ke = jax.random.split(k)
            u, sol = self.plan(p, sc, y, sol, kp)
            s2, y2, r = env_step(self.prob, s, y, u, ke)
            return (s2, y2, sol), (s2, y2, u, r)

        sol0 = jnp.zeros((self.cfg.H, self.d_u))          # (lb + ub) / 2
        _, (S, Y, U, R) = jax.lax.scan(body, (s, y, sol0), jax.random.split(kn, self.prob.ep_len))
        return S, jnp.concatenate([y[None], Y]), U, R

    def _episode_random(self, k0, ky, kn):
        s, y = self._reset(k0, ky)

        def body(c, k):
            s, y = c
            ka, ke = jax.random.split(k)
            u = jax.random.uniform(ka, (self.d_u,), minval=-self.u_max, maxval=self.u_max)
            s2, y2, r = env_step(self.prob, s, y, u, ke)
            return (s2, y2), (s2, y2, u, r)

        _, (S, Y, U, R) = jax.lax.scan(body, (s, y), jax.random.split(kn, self.prob.ep_len))
        return S, jnp.concatenate([y[None], Y]), U, R

    # ------------------------------------------------------------- experiment
    def fit_scaler(self, X, T, n):
        """Input scaler of the ensemble (TensorStandardScaler of the authors' code); with the bonus also the standard
        deviation of the targets Δy, which normalises u_dis."""
        sc = PE.fit_scaler(X, n)
        if self.beta != 0.0:
            sc["tsd"] = PE.fit_scaler(T, n)["sd"]
        return sc

    def run(self, seed, episodes, log=print):
        import time
        c = self.cfg
        key = jax.random.PRNGKey(seed + 1000)
        key, ki = jax.random.split(key)
        p, opt = self.pe.init(ki)
        X = np.zeros((self.Nmax, self.d_y + self.d_u), np.float32)
        T = np.zeros((self.Nmax, self.d_y), np.float32)
        n, sc, hist, traj = 0, None, [], []
        for e in range(episodes):
            t0 = time.time()
            k0, ky, kn = episode_keys(seed, e)
            if e == 0:
                S, Y, U, R = self._rand_ep(k0, ky, kn)
            else:
                S, Y, U, R = self._mpc_ep(p, sc, k0, ky, kn)
            S, Y, U, R = map(np.asarray, (S, Y, U, R))
            t_act = time.time() - t0
            L = self.prob.ep_len
            X[n:n + L] = np.concatenate([Y[:-1], U], 1)
            T[n:n + L] = Y[1:] - Y[:-1]
            n += L
            # train on all data (MPC.train -> BNN.train(epochs=5, batch=32, holdout 0))
            t1 = time.time()
            Xj, Tj = jnp.asarray(X), jnp.asarray(T)
            sc = self.fit_scaler(Xj, Tj, n)
            key, kb = jax.random.split(key)
            idxs = self.pe.boot_idxs(kb, n, self.Nmax + c.batch)
            for ep in range(c.epochs):
                key, ks = jax.random.split(key)
                p, opt, idxs = self.pe.epoch(p, opt, sc, Xj, Tj, n, idxs, c.batch, ks)
            mse = np.asarray(self.pe.mse(p, sc, Xj[:n], Tj[:n])).tolist()
            row = episode_metrics(self.prob, S, R)
            row.update(episode=e, wall_s=time.time() - t0, act_s=t_act, train_s=time.time() - t1,
                       env_steps=n, model_mse_train=mse, nan_ok=bool(np.isfinite(S).all() and np.isfinite(U).all()))
            hist.append(row)
            traj.append((S, U))
            log(f"pets ep{e} prim {row['primary']:.2f} ret {row['return']:.1f} succ {row['success']} "
                f"act {t_act:.0f}s train {row['train_s']:.1f}s mse {np.mean(mse):.2e}")
        return hist, traj

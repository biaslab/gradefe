"""MBPO: model-based policy optimisation (Janner, Fu, Zhang, Levine 2019).

Settings and their source (jannerm/mbpo, the authors' code). We use the config of the closest task in the
paper's code, InvertedPendulum (examples/config/inverted_pendulum/0.py: 1-D action, low-dimensional state):
- epoch_length 250, model_train_freq 250, n_train_repeat 10 (SAC updates per env step), real_ratio 0.05,
  rollout_batch_size 1e5, rollout_schedule [1, 15, 1, 1] (k = 1), model_retain_epochs 1, num_networks 7,
  num_elites 5, hidden_dim 200, deterministic False, target_entropy −0.05, discount 0.99, tau 5e-3,
  n_initial_exploration_steps 500 (uniform random policy)
- model (mbpo/models/constructor.py): 4 hidden layers × 200 swish, weight decays
  (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4), Adam lr 1e-3; PE loss as PETS (mbpo/models/bnn.py)
- model training (mbpo.py _train_model, bnn.py train): all env data, holdout 20% (≤ 5000), batch 256, bootstrap,
  train until no member improves its holdout MSE by > 1% for 5 epochs, restore each member's best snapshot,
  elites = the 5 lowest holdout MSE
- model rollouts (fake_env.py): start states from the env pool, a ~ π (stochastic), one random elite per
  sample, y' = y + μ + σ ε; model pool of size retain · k · rollout_batch · epoch_length / train_freq = 1e5
- SAC: softlearning SAC (sac.py here) with batch 256 drawn 5% env pool / 95% model pool.
Departure (in MBPO's favour, same information as PETS and the active inference agent): the reward of a model
transition is the known r = log p̂(y') of the predicted y' instead of a learned reward head. target entropy
−0.05 per action dimension.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .common import env_step, episode_keys, episode_metrics
from .ensemble import PE
from .sac import SAC, Config as SACConfig, buf_add, buf_init, buf_sample


class Config(NamedTuple):
    n_nets: int = 7
    n_elites: int = 5
    hidden: tuple = (200, 200, 200, 200)
    wd: tuple = (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4)
    lr: float = 1e-3
    model_batch: int = 256
    holdout_ratio: float = 0.2
    max_holdout: int = 5000
    max_epochs_since_update: int = 5
    model_train_freq: int = 250
    rollout_batch: int = 100_000
    rollout_length: int = 1
    real_ratio: float = 0.05
    n_train_repeat: int = 10
    init_explore: int = 500
    target_entropy_per_dim: float = -0.05
    chunk: int = 50


class MBPO:
    def __init__(self, prob, cfg=Config(), max_episodes=50):
        self.prob, self.cfg = prob, cfg
        env = prob.env
        self.d_y, self.d_u = env.d_y, env.d_u
        assert prob.ep_len % cfg.chunk == 0 and cfg.model_train_freq % cfg.chunk == 0
        assert cfg.init_explore % cfg.chunk == 0
        self.sac = SAC(self.d_y, self.d_u, SACConfig(target_entropy=cfg.target_entropy_per_dim * self.d_u))
        self.pe = PE(self.d_y + self.d_u, self.d_y, cfg.n_nets, cfg.hidden, cfg.wd, cfg.lr)
        self.Nmax = max_episodes * prob.ep_len
        self.pool_size = cfg.rollout_length * cfg.rollout_batch     # retain 1, epoch_length = train_freq
        self.n_env_b = int(256 * cfg.real_ratio)
        self._chunk_rand = jax.jit(lambda *a: self._chunk(*a, explore=True))
        self._chunk_pol = jax.jit(lambda *a: self._chunk(*a, explore=False))
        self._rollout = jax.jit(self._rollout_fn)
        self._hmse = jax.jit(self._holdout_mse)

    # ------------------------------------------------------------- env interaction (+ SAC updates)
    def _chunk(self, st, buf, mpool, s, y, keys, explore):
        env, sac, c = self.prob.env, self.sac, self.cfg

        def body(carry, k):
            s, y, st, buf = carry
            ka, ke, ku = jax.random.split(k, 3)
            if explore:
                a = jax.random.uniform(ka, (self.d_u,), minval=-1.0, maxval=1.0)
            else:
                a, _ = sac.sample(st["pi"], y, ka)
            s2, y2, r = env_step(self.prob, s, y, env.u_max * a, ke)
            buf = buf_add(buf, y, a, r, y2)
            if not explore:
                def one(st, kk):
                    k1, k2, k3 = jax.random.split(kk, 3)
                    be = buf_sample(buf, k1, self.n_env_b)
                    bm = buf_sample(mpool, k2, 256 - self.n_env_b)
                    b = tuple(jnp.concatenate([x1, x2]) for x1, x2 in zip(be, bm))
                    return sac.update(st, b, k3), None
                st = jax.lax.scan(one, st, jax.random.split(ku, c.n_train_repeat))[0]
            return (s2, y2, st, buf), (s2, env.u_max * a, r)

        (s, y, st, buf), out = jax.lax.scan(body, (s, y, st, buf), keys)
        return st, buf, s, y, out

    # ------------------------------------------------------------- model
    def _holdout_mse(self, p, sc, Xh, Th, nh):
        mean, _ = self.pe.forward(p, sc, jnp.broadcast_to(Xh, (self.pe.B,) + Xh.shape))
        m = (jnp.arange(Xh.shape[0]) < nh)[None, :, None]
        return jnp.sum(jnp.where(m, (mean - Th) ** 2, 0.0), (1, 2)) / (nh * self.d_y)

    def train_model(self, p, opt, buf, rng, key):
        c = self.cfg
        n = int(buf.n)
        X = np.concatenate([np.asarray(buf.o[:n]), np.asarray(buf.a[:n])], 1)
        T = np.asarray(buf.o2[:n]) - np.asarray(buf.o[:n])
        perm = rng.permutation(n)
        nh = min(int(n * c.holdout_ratio), c.max_holdout)
        ntr = n - nh
        Xt = np.zeros((self.Nmax, X.shape[1]), np.float32)
        Tt = np.zeros((self.Nmax, T.shape[1]), np.float32)
        Xt[:ntr], Tt[:ntr] = X[perm[nh:]], T[perm[nh:]]
        Xh = np.zeros((c.max_holdout, X.shape[1]), np.float32)
        Th = np.zeros((c.max_holdout, T.shape[1]), np.float32)
        Xh[:nh], Th[:nh] = X[perm[:nh]], T[perm[:nh]]
        Xt, Tt, Xh, Th = map(jnp.asarray, (Xt, Tt, Xh, Th))
        sc = PE.fit_scaler(Xt, ntr)
        key, kb = jax.random.split(key)
        idxs = self.pe.boot_idxs(kb, ntr, self.Nmax + c.model_batch)
        best = np.full(self.pe.B, 1e10)
        snap = p
        since, epochs = 0, 0
        while True:
            key, ks = jax.random.split(key)
            p, opt, idxs = self.pe.epoch(p, opt, sc, Xt, Tt, ntr, idxs, c.model_batch, ks)
            epochs += 1
            hl = np.asarray(self._hmse(p, sc, Xh, Th, nh))
            imp = (best - hl) / best > 0.01
            if imp.any():
                best = np.where(imp, hl, best)
                m = jnp.asarray(imp)
                snap = {"W": [jnp.where(m[:, None, None], a, b) for a, b in zip(p["W"], snap["W"])],
                        "b": [jnp.where(m[:, None, None], a, b) for a, b in zip(p["b"], snap["b"])],
                        "max_lv": p["max_lv"], "min_lv": p["min_lv"]}
                since = 0
            else:
                since += 1
            if since > c.max_epochs_since_update:
                break
        p = snap
        hl = np.asarray(self._hmse(p, sc, Xh, Th, nh))
        elites = np.argsort(hl)[:c.n_elites]
        return p, opt, sc, jnp.asarray(elites), dict(epochs=epochs, holdout_mse=hl.tolist(), n=n)

    def _rollout_fn(self, st, p, sc, elites, buf, key):
        """k = 1 model step from rollout_batch env-pool states (fake_env.step, deterministic=False)."""
        c = self.cfg
        k1, k2, k3, k4 = jax.random.split(key, 4)
        o = buf_sample(buf, k1, c.rollout_batch)[0]
        a, _ = self.sac.sample(st["pi"], o, k2)
        B = self.pe.B
        x = jnp.broadcast_to(jnp.concatenate([o, a], -1), (B,) + (o.shape[0], self.d_y + self.d_u))
        mean, lv = self.pe.forward(p, sc, x)
        samples = o + mean + jnp.exp(0.5 * lv) * jax.random.normal(k3, mean.shape)
        mi = elites[jax.random.randint(k4, (o.shape[0],), 0, elites.shape[0])]
        o2 = samples[mi, jnp.arange(o.shape[0])]
        r = jax.vmap(self.prob.reward)(o, self.prob.env.u_max * a, o2)
        return o, a, r, o2

    # ------------------------------------------------------------- experiment
    def run(self, seed, episodes, log=print):
        import time
        c, L = self.cfg, self.prob.ep_len
        rng = np.random.default_rng(seed + 3000)
        key = jax.random.PRNGKey(seed + 3000)
        key, k1, k2 = jax.random.split(key, 3)
        st = self.sac.init(k1)
        p, opt = self.pe.init(k2)
        buf = buf_init(self.Nmax, self.d_y, self.d_u)
        mpool = buf_init(self.pool_size, self.d_y, self.d_u)
        t, hist, traj, mlogs = 0, [], [], []
        for e in range(episodes):
            t0 = time.time()
            k0, ky, kn = episode_keys(seed, e)
            s = self.prob.env.reset(k0)
            y = self.prob.env.observe(s, ky)
            keys = jax.random.split(kn, L)
            outs, t_model = [], 0.0
            for j in range(L // c.chunk):
                if t >= c.init_explore and (t - c.init_explore) % c.model_train_freq == 0:
                    tm = time.time()
                    key, kt, kr = jax.random.split(key, 3)
                    p, opt, sc, elites, ml = self.train_model(p, opt, buf, rng, kt)
                    o, a, r, o2 = self._rollout(st, p, sc, elites, buf, kr)
                    mpool = mpool._replace(o=o, a=a, r=r, o2=o2, n=jnp.asarray(self.pool_size, jnp.int32))
                    t_model += time.time() - tm
                    ml["t"] = t
                    mlogs.append(ml)
                f = self._chunk_rand if t < c.init_explore else self._chunk_pol
                st, buf, s, y, out = f(st, buf, mpool, s, y, keys[j * c.chunk:(j + 1) * c.chunk])
                outs.append(out)
                t += c.chunk
            S, U, R = (np.concatenate([np.asarray(o[i]) for o in outs]) for i in range(3))
            row = episode_metrics(self.prob, S, R)
            row.update(episode=e, wall_s=time.time() - t0, model_s=t_model, env_steps=t,
                       alpha=float(np.exp(st["log_alpha"])),
                       model_epochs=[m["epochs"] for m in mlogs if m["t"] >= t - L],
                       nan_ok=bool(np.isfinite(S).all() and np.isfinite(U).all()))
            hist.append(row)
            traj.append((S, U))
            log(f"mbpo ep{e} prim {row['primary']:.2f} ret {row['return']:.1f} succ {row['success']} "
                f"alpha {row['alpha']:.3f} {row['wall_s']:.1f}s (model {t_model:.1f}s, epochs {row['model_epochs']})")
        return hist, traj

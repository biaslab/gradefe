"""Online F_EFE agent with a learned world model.

Per environment step (inside one jitted scan per segment of `learn_every` steps):
  perceive  q(x_t) as n_filter sample paths of the amortised filter; the planner receives their moments
            N(m_t, diag v_t), and every simulated trajectory draws its own x_0 ~ N(m_t, v_t) and θ ~ q(θ).
  plan      K Adam steps on F_EFE (imagine.plan; K0 at the start of an episode).
  act       the mode of q(u_1 | x_0) at the belief mean; the next plan starts from the shifted plan.
Every `learn_every` steps the agent learns from all data so far: `learn_steps` Adam steps on the negative ELBO for the
feature networks, the noise covariances and the filter (warm-started, with the Adam state kept across updates), then
the exact update of q(θ), Σ_x and σ_y. After an update inside an episode, the new filter is rerun over the
observations of the episode so far, so that the belief matches the new latent space.

Data buffer: non-overlapping chunks of `chunk` transitions in an array of fixed capacity max_episodes · ep_len / chunk
with a validity mask, so nothing recompiles as data grows. The first state of every chunk gets the prior
p(x_0) = N(0, I). The capacity sets the padding of the buffer and with it the float32 reduction order of the ELBO
gradients, so a run reproduces the paper runs bit for bit only with the paper's capacity (configs.CAPACITY_EPISODES).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import imagine
from . import perception as P
from .objective import ALL_TERMS


class Config(NamedTuple):
    """Agent settings; the defaults are the paper configuration (paper, App. B)."""
    T: int = 40              # planning horizon
    K: int = 10              # Adam steps on q(u) per environment step and per candidate plan
    K0: int = 100            # Adam steps at the start of an episode
    n_mc: int = 16           # simulated trajectories per gradient estimate
    lr_plan: float = 0.05
    n_starts: int = 2        # candidate plans per step: the warm start and n_starts − 1 fresh plans (imagine.plan)
    n_select: int = 128      # trajectories of the common-random-number estimate that selects among the candidates
    n_filter: int = 32       # filter sample paths
    ep_len: int = 300
    learn_every: int = 100   # learn every `learn_every` environment steps (must divide ep_len)
    chunk: int = 50          # sequence length in the data buffer (must divide learn_every)
    learn_steps: int = 250   # ELBO Adam steps per learning event
    batch: int = 16
    lr_learn: float = 1e-3
    refresh_n: int = 4       # filter sample paths per sequence in the exact q(θ) update
    max_episodes: int = 10   # buffer capacity in episodes


class OnlineAgent:
    def __init__(self, model, env, task, terms=ALL_TERMS, cfg=Config(), enc_hidden=64):
        assert cfg.ep_len % cfg.learn_every == 0 and cfg.learn_every % cfg.chunk == 0
        self.m, self.env, self.task, self.terms, self.cfg = model, env, task, tuple(terms), cfg
        self.enc_hidden = enc_hidden
        self.cap = cfg.max_episodes * cfg.ep_len // cfg.chunk
        self.opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(cfg.lr_learn))
        self.reset = jax.jit(self._reset)
        self.segment = jax.jit(self._segment)
        self._learn_jit = jax.jit(self._learn)
        self.refilter = jax.jit(self._refilter)

    # ---------------------------------------------------------------------- state
    def init(self, key):
        """From scratch: random networks, q(θ) = prior, empty buffer."""
        c, m = self.cfg, self.m
        k1, k2 = jax.random.split(key)
        params, enc = m.init(k1), P.enc_init(m, k2, hidden=self.enc_hidden)
        st = {"params": params, "enc": enc, "opt": self.opt.init((params, enc)),
              "Y": jnp.zeros((self.cap, c.chunk + 1, m.d_y)), "U": jnp.zeros((self.cap, c.chunk, m.d_u)),
              "n": jnp.zeros((), jnp.int32)}
        # strong dtypes (x + 0 is exact), so the first learning event does not retrace the jitted functions
        return jax.tree.map(lambda x: x + jnp.zeros((), jnp.result_type(x)), st)

    def belief(self, parts):
        return parts.mean(0), parts.var(0) + 1e-12

    def _plan(self, params, q, parts, key, steps, n_starts=None):
        """imagine.plan with the agent's settings. Pass n_starts=1 when q is itself the initial factor (start of an
        episode), where a fresh candidate would only repeat it."""
        mx, vx = self.belief(parts)
        c = self.cfg
        return imagine.plan(self.m, params, self.task, q, mx, key, steps, self.env.u_max, c.n_mc, c.lr_plan,
                            terms=self.terms, x0_var=vx, n_starts=c.n_starts if n_starts is None else n_starts,
                            n_select=c.n_select)

    def _reset(self, st, key):
        c, m, env = self.cfg, self.m, self.env
        k0, ky, kf, kp = jax.random.split(key, 4)
        s = env.reset(k0)
        y0 = env.observe(s, ky)
        mu, v = P.enc0(st["enc"], y0)
        parts = mu + jnp.sqrt(v) * jax.random.normal(kf, (c.n_filter, m.d_x))
        q0 = imagine.init_q(c.T, m.d_u, m.d_x)
        q, _ = self._plan(st["params"], q0, parts, kp, c.K0, n_starts=1)
        return {"s": s, "t": jnp.zeros((), jnp.int32), "parts": parts, "q": q,
                "y": jnp.zeros((c.ep_len + 1, m.d_y)).at[0].set(y0), "u": jnp.zeros((c.ep_len, m.d_u))}

    # ---------------------------------------------------------------------- acting
    def plan_terms(self, params, q, parts, key, n=16):
        """Diagnostics of a plan, averaged over n simulated trajectories and the horizon: −log p̂(y), the information
        gain about θ_dyn, the information gain about θ_obs, and the median of −log p̂(y). Returns [4]."""
        m, task = self.m, self.task
        mx, vx = self.belief(parts)
        _, (xs, us, ys) = imagine.rollout(m, params, task, q, mx, key, self.env.u_max, n, ("pref",), vx, full=True)
        r = jnp.stack([-jax.vmap(jax.vmap(task.log_pref))(ys),
                       jax.vmap(jax.vmap(lambda x, u: m.dyn_info_gain(params, x, u)))(xs[:, :-1], us),
                       jax.vmap(jax.vmap(lambda x: m.obs_novelty(params, x)))(xs[:, 1:])], -1)
        return jnp.concatenate([r.mean((0, 1)), jnp.median(r[..., 0])[None]])

    def _segment(self, st, ep, key):
        """`learn_every` environment steps: perceive, plan, act, shift."""
        c, m, env, params, enc = self.cfg, self.m, self.env, st["params"], st["enc"]

        def body(e, k):
            kp, kt, ks, ky, kf = jax.random.split(k, 5)
            q, Fs = self._plan(params, e["q"], e["parts"], kp, c.K)
            u = imagine.act_mode(q, env.u_max)
            terms = self.plan_terms(params, q, e["parts"], kt)
            mx, _ = self.belief(e["parts"])
            ig_exec = m.dyn_info_gain(params, mx, u)
            s = env.step(e["s"], u, ks)
            y = env.observe(s, ky)
            parts = jax.vmap(lambda x, kk: self._enc_sample(enc, x, u, y, kk))(
                e["parts"], jax.random.split(kf, c.n_filter))
            t = e["t"]
            e = {"s": s, "t": t + 1, "parts": parts, "q": imagine.shift(q),
                 "y": e["y"].at[t + 1].set(y), "u": e["u"].at[t].set(u)}
            return e, {"s": s, "u": u, "F": Fs[-1], "terms": terms, "ig_exec": ig_exec,
                       "bvar": parts.var(0).mean()}

        return jax.lax.scan(body, ep, jax.random.split(key, c.learn_every))

    def _enc_sample(self, enc, x, u, y, k):
        mu, v = P.enct(enc, x, u, y)
        return mu + jnp.sqrt(v) * jax.random.normal(k, mu.shape)

    # ---------------------------------------------------------------------- learning
    def check_capacity(self, n):
        """Raise if one more learning event would overflow the buffer (`n` chunks stored). The jitted scatter would
        otherwise drop the new data silently."""
        c = self.cfg
        n_new = c.learn_every // c.chunk
        n_max = int(jnp.max(jnp.asarray(n)))
        if n_max + n_new > self.cap:
            raise ValueError(f"learn buffer full: {n_max} + {n_new} chunks > capacity {self.cap} "
                             f"(max_episodes={c.max_episodes}, ep_len={c.ep_len}, chunk={c.chunk}); build the agent "
                             f"with a larger max_episodes")

    def learn(self, st, ep, key):
        """Append the last `learn_every` steps of the episode to the buffer and learn from all data."""
        self.check_capacity(st["n"])
        return self._learn_jit(st, ep, key)

    def _learn(self, st, ep, key):
        c, m = self.cfg, self.m
        n_new = c.learn_every // c.chunk
        t0 = ep["t"] - c.learn_every
        Y, U, n = st["Y"], st["U"], st["n"]
        for i in range(n_new):
            s0 = t0 + i * c.chunk
            Y = Y.at[n + i].set(jax.lax.dynamic_slice_in_dim(ep["y"], s0, c.chunk + 1))
            U = U.at[n + i].set(jax.lax.dynamic_slice_in_dim(ep["u"], s0, c.chunk))
        n = n + n_new
        mask = (jnp.arange(self.cap) < n).astype(Y.dtype)
        n_trans = n * c.chunk

        def step(carry, k):
            params, enc, os = carry
            k1, k2, _ = jax.random.split(k, 3)
            idx = jax.random.randint(k1, (c.batch,), 0, n)
            l, g = jax.value_and_grad(lambda pe: P.loss_fn(m, pe[0], pe[1], Y[idx], U[idx], k2, n_trans))(
                (params, enc))
            upd, os = self.opt.update(g, os)
            params, enc = optax.apply_updates((params, enc), upd)
            return (params, enc, os), l

        kl, _, kr = jax.random.split(key, 3)
        (params, enc, os), losses = jax.lax.scan(step, (st["params"], st["enc"], st["opt"]),
                                                 jax.random.split(kl, c.learn_steps))
        params = P.refresh(m, params, enc, {"y": Y, "u": U}, kr, n=c.refresh_n, mask=mask)
        st = {"params": params, "enc": enc, "opt": os, "Y": Y, "U": U, "n": n}
        return st, {"loss_first": losses[0], "loss_last": losses[-1]}

    def _refilter(self, st, ep, key):
        """Rerun the filter over the episode so far under the current networks."""
        c, m, enc = self.cfg, self.m, st["enc"]
        k0, ks = jax.random.split(key)
        mu, v = P.enc0(enc, ep["y"][0])
        parts = mu + jnp.sqrt(v) * jax.random.normal(k0, (c.n_filter, m.d_x))

        def body(x, inp):
            i, u, y, k = inp
            xn = jax.vmap(lambda xx, kk: self._enc_sample(enc, xx, u, y, kk))(x, jax.random.split(k, c.n_filter))
            return jnp.where(i < ep["t"], xn, x), None

        parts, _ = jax.lax.scan(body, parts, (jnp.arange(c.ep_len), ep["u"], ep["y"][1:],
                                              jax.random.split(ks, c.ep_len)))
        return {**ep, "parts": parts}

    # ---------------------------------------------------------------------- episode
    def run_episode(self, st, key, learn=True):
        """One episode, learning every `learn_every` steps. Returns (state, episode, step logs, learning logs)."""
        c = self.cfg
        kr, key = jax.random.split(key)
        ep = self.reset(st, kr)
        logs, llogs = [], []
        for j in range(c.ep_len // c.learn_every):
            ks, kl, kf = jax.random.split(jax.random.fold_in(key, j), 3)
            ep, lg = self.segment(st, ep, ks)
            logs.append(lg)
            if learn:
                st, ll = self.learn(st, ep, kl)
                llogs.append(ll)
                if j + 1 < c.ep_len // c.learn_every:
                    ep = self.refilter(st, ep, kf)
        logs = jax.tree.map(lambda *a: jnp.concatenate(a), *logs)
        return st, ep, logs, llogs

"""Greedy evaluation episodes for SAC and MBPO.

SAC and MBPO act with sampled actions u_max · tanh(μ + σ ε) during training, while PETS and the F_EFE agent act without
added noise. To score all methods on noise-free behaviour, SAC and MBPO are scored on one evaluation episode after
every training episode: actions u_max · tanh(μ(y)), no learning, the same s_0 and y_0 as the training episode and their
own noise keys (fold_in(k_noise, EVAL_KEY)). The wrapper records the latest SAC state from the learner's jitted
episode or chunk functions and runs the evaluation from the learner's per-episode log callback, so it changes no
training state and no random stream of the learner.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .common import env_step, episode_keys, episode_metrics

EVAL_KEY = 10**6
WRAP = {"sac": ["_ep"], "mbpo": ["_chunk_rand", "_chunk_pol"]}     # functions that return the SAC state first


class GreedyEval:
    def __init__(self, algo, prob, seed, method):
        self.algo, self.prob, self.seed, self.e, self.st, self.rows = algo, prob, seed, 0, None, []
        for nm in WRAP[method]:
            setattr(algo, nm, self._recorder(getattr(algo, nm)))
        self._ep = jax.jit(self._episode)

    def _recorder(self, f):
        def g(st, *a):
            out = f(st, *a)
            self.st = out[0]
            return out
        return g

    def _episode(self, pi, k0, ky, kn):
        env, sac = self.prob.env, self.algo.sac
        s = env.reset(k0)
        y = env.observe(s, ky)

        def body(c, k):
            s, y = c
            mu, _ = sac._dist(pi, y)
            u = env.u_max * jnp.tanh(mu)
            s2, y2, r = env_step(self.prob, s, y, u, k)
            return (s2, y2), (s2, u, r)

        _, out = jax.lax.scan(body, (s, y), jax.random.split(kn, self.prob.ep_len))
        return out

    def log(self, msg):
        """Per-episode callback of the learner: run the evaluation episode with the latest policy."""
        k0, ky, kn = episode_keys(self.seed, self.e)
        S, U, R = map(np.asarray, self._ep(self.st["pi"], k0, ky, jax.random.fold_in(kn, EVAL_KEY)))
        row = episode_metrics(self.prob, S, R)
        self.rows.append(dict(row=row, s=S, u=U))
        print(f"{msg} | eval frac {row['success_frac']:.2f} succ {row['success']}", flush=True)
        self.e += 1

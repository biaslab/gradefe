"""Problems, keys, rewards and success metrics shared by the baselines.

The problems come from gradefe.problems, the table the F_EFE agent runs on, so environments, preferences,
episode lengths and success metrics are the same for every method.

Reward: r_t = log p̂(y_{t+1}), the preference evaluated on the next observation. No shaping.

Initial states: episode e of a seed starts from the same s_0 and y_0 as the agent's episode e (see episode_keys).
The process and observation noise during the episode come from a separate stream, because the agent's noise draws
are interleaved with the keys of its planner.
"""
from typing import Callable, NamedTuple

import jax
import numpy as np

from gradefe import problems as PB
from gradefe.efe.api import Env
from gradefe.efe.configs import episode_key


class Problem(NamedTuple):
    name: str
    env: Env
    reward: Callable          # (y, u, y_next) -> scalar
    ep_len: int
    kind: str                 # success test (problems.success_row)


def get_problem(name):
    env, task = PB.env_task(name)
    return Problem(name, env, lambda y, u, y2: task.log_pref(y2), PB.ep_len(name), PB.kind(name))


def episode_keys(seed, e):
    """(k0, ky, k_noise). k0 and ky give the agent's s_0 and y_0 of episode e (agent.OnlineAgent.run_episode splits
    episode_key(seed, e) into the reset key, and the reset key into the keys of s_0 and y_0); k_noise drives the rest
    of the episode."""
    kr = jax.random.split(episode_key(seed, e))[0]
    k0, ky, _, _ = jax.random.split(kr, 4)
    return k0, ky, jax.random.fold_in(jax.random.PRNGKey(seed + 424242), e)


def env_step(prob, s, y, u, key):
    """One environment step: (s', y', r) with r = reward(y, u, y')."""
    ks, ky = jax.random.split(key)
    s2 = prob.env.step(s, u, ks)
    y2 = prob.env.observe(s2, ky)
    return s2, y2, prob.reward(y, u, y2)


def episode_metrics(prob, S, R):
    """Success row of an episode (problems.success_row on the post-step states, as for the agent) and its return.
    S [ep_len, d_s] post-step states, R [ep_len] rewards."""
    S, R = np.asarray(S), np.asarray(R)
    row = PB.success_row(prob.kind, S)
    row["return"] = float(R.sum())
    row["success"] = bool(PB.success_of(prob.kind, [row]))
    return row

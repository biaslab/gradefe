"""Interfaces shared by the agent, the world model and the environments.

All functions are pure and work under jit and grad. Arrays are unbatched (callers vmap); shapes are x [d_x], u [d_u],
y [d_y]. `params` is the world model's pytree (feature networks and q(θ) statistics) and `theta` one draw from q(θ).
"""
from typing import Any, Callable, NamedTuple, Protocol

import jax

Array = jax.Array
PRNGKey = jax.Array
Pytree = Any


class WorldModel(Protocol):
    d_x: int
    d_u: int
    d_y: int

    def sample_theta(self, params: Pytree, key: PRNGKey) -> Pytree:
        """Draw θ ~ q(θ). Planning draws one θ per simulated trajectory."""

    def dyn_sample(self, params: Pytree, theta: Pytree, x: Array, u: Array, key: PRNGKey) -> Array:
        """Reparameterised x_t ~ p(x_t | x_{t−1} = x, u_t = u, θ)."""

    def dyn_entropy(self, params: Pytree, x: Array, u: Array) -> Array:
        """H[x_t | x_{t−1} = x, u_t = u] of the transition marginalised over q(θ). Scalar."""

    def obs_sample(self, params: Pytree, theta: Pytree, x: Array, key: PRNGKey) -> Array:
        """Reparameterised y ~ p(y | x, θ)."""

    def obs_cond_entropy(self, params: Pytree, x: Array) -> Array:
        """E_q(θ) H[p(y | x, θ)] (ambiguity). Scalar."""

    def obs_marg_entropy(self, params: Pytree, x: Array) -> Array:
        """H[∫ q(θ) p(y | x, θ) dθ]. Scalar."""


class Task(NamedTuple):
    """A task is a preference over observations only."""
    log_pref: Callable[[Array], Array]  # y -> log p̂(y), unnormalised


class Env(NamedTuple):
    """Functional JAX environment. The agent sees only y."""
    d_s: int
    d_u: int
    d_y: int
    reset: Callable[[PRNGKey], Array]                    # key -> s_0
    step: Callable[[Array, Array, PRNGKey], Array]       # (s, u, key) -> s' (u is clipped inside)
    observe: Callable[[Array, PRNGKey], Array]           # (s, key) -> y
    u_max: float                                          # actions live in [−u_max, u_max]^d_u

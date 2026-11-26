"""Minimal pure-JAX multilayer perceptrons. Parameters are lists of (W, b)."""
import jax
import jax.numpy as jnp


def mlp_init(key, sizes, scale=1.0):
    params = []
    for k, (m, n) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        params.append((jax.random.normal(k, (m, n)) * scale / jnp.sqrt(m), jnp.zeros(n)))
    return params


def mlp_apply(params, x, act=jax.nn.silu, final_act=None):
    for W, b in params[:-1]:
        x = act(x @ W + b)
    W, b = params[-1]
    x = x @ W + b
    return x if final_act is None else final_act(x)

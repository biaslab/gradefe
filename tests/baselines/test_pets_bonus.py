"""PETS with the ensemble-disagreement bonus: closed form of the bonus, β = 0 is PETS, the β-weighted cost checked by
hand, the target scaler."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradefe  # noqa: F401  (x64)
from gradefe.baselines.common import get_problem
from gradefe.baselines.pets import PETS, Config

CFG = Config(pop=8, elites=3, iters=2, H=4, npart=10, hidden=(8, 8, 8))


def _setup(beta=0.0, bonus_n=None, name="pend_sparse"):
    P = PETS(get_problem(name), CFG, max_episodes=2, beta=beta, bonus_n=bonus_n)
    p, _ = P.pe.init(jax.random.PRNGKey(0))
    d = P.d_y + P.d_u
    sc = {"mu": jnp.zeros(d), "sd": jnp.ones(d), "tsd": jnp.array([0.5, 2.0, 1.0])}
    return P, p, sc


def _inputs():
    acs = jax.random.uniform(jax.random.PRNGKey(1), (CFG.pop, CFG.H, 1), minval=-2.0, maxval=2.0)
    return acs, jnp.array([-1.0, 0.1, 0.3]), jax.random.PRNGKey(2)


def test_disagreement_closed_form_and_zero_when_members_agree():
    P, p, sc = _setup(1.0)
    y, u = jnp.array([[0.3, -0.9, 0.5], [1.0, 0.0, -2.0]]), jnp.array([[0.4], [-1.0]])
    d = np.asarray(P.bonus(p, sc, y, u))
    x = jnp.concatenate([y, u], -1)
    member = lambda b: jax.tree.map(lambda a: a[b:b + 1] if a.ndim == 3 else a, p)      # noqa: E731
    means = np.stack([np.asarray(P.pe.forward(member(b), sc, x[None])[0][0]) for b in range(CFG.n_nets)])
    ref = np.mean(means.var(0, ddof=0) / np.asarray(sc["tsd"]) ** 2, -1)
    np.testing.assert_allclose(d, ref, rtol=1e-6)
    assert np.all(d > 0)
    p_same = jax.tree.map(lambda a: jnp.broadcast_to(a[:1], a.shape) if a.ndim == 3 else a, p)
    np.testing.assert_allclose(P.bonus(p_same, sc, y, u), 0.0, atol=1e-12)


def test_beta_zero_is_pets_and_bonus_branch_uses_same_particles(monkeypatch):
    acs, y0, key = _inputs()
    P0, p, sc = _setup(0.0)
    c0 = np.asarray(P0._costs(p, sc, y0, acs, key))
    # β = 0 skips the bonus statically: the bonus code is never traced
    def boom(*a, **k):
        raise AssertionError("bonus traced at beta = 0")
    monkeypatch.setattr(P0, "bonus", boom)
    monkeypatch.setattr(P0, "_costs_bonus", boom)
    assert np.array_equal(np.asarray(P0._costs(p, sc, y0, acs, key)), c0)
    # a negligible β: the bonus branch reproduces the PETS cost bit for bit (same particles, same draws)
    Pt, _, _ = _setup(1e-300)
    assert np.array_equal(np.asarray(Pt._costs(p, sc, y0, acs, key)), c0)


def test_beta_zero_is_pets_and_bonus_cost_by_hand():
    acs, y0, key = _inputs()
    P0, p, sc = _setup(0.0)
    c0 = np.asarray(P0._costs(p, sc, y0, acs, key))
    nb = 2
    P2, _, _ = _setup(2.0, bonus_n=nb)
    c2 = np.asarray(P2._costs(p, sc, y0, acs, key))
    B, Pp = CFG.n_nets, CFG.npart // CFG.n_nets
    y = jnp.broadcast_to(y0, (B, CFG.pop * Pp, 3))
    a_all = jnp.repeat(acs, Pp, axis=0)
    k, bon = key, np.zeros(CFG.pop)
    for t in range(CFG.H):
        k, ks = jax.random.split(k)
        for b in range(nb):                                   # first particle of members 0, ..., nb − 1
            bon += np.asarray(P2.bonus(p, sc, y[b, ::Pp], acs[:, t])) / nb
        y = P2.pe.sample_next(p, sc, y, jnp.broadcast_to(a_all[:, t], (B, CFG.pop * Pp, 1)), ks)
    np.testing.assert_allclose(c2, c0 - 2.0 * bon, rtol=1e-10)
    assert np.all(bon > 0)


def test_fit_scaler_adds_target_sd_only():
    P, _, _ = _setup(1.0)
    P0, _, _ = _setup(0.0)
    X = jnp.asarray(np.random.default_rng(0).normal(size=(12, 4)))
    T = jnp.asarray(np.random.default_rng(1).normal(size=(12, 3)) * np.array([0.1, 1.0, 3.0]))
    sc = P.fit_scaler(X, T, 9)
    base = P0.fit_scaler(X, T, 9)
    assert set(base) == {"mu", "sd"} and set(sc) == {"mu", "sd", "tsd"}
    np.testing.assert_array_equal(sc["mu"], base["mu"])
    np.testing.assert_allclose(sc["tsd"], np.asarray(T[:9]).std(0), rtol=1e-6)


@pytest.mark.slow
def test_pets_bonus_episode_smoke():
    prob = get_problem("pend_sparse")._replace(ep_len=5)
    hist, _ = PETS(prob, CFG, max_episodes=2, beta=1.0, bonus_n=1).run(0, 2, log=lambda s: None)
    assert len(hist) == 2 and all(h["nan_ok"] for h in hist)

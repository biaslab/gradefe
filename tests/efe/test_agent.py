import jax
import numpy as np
import pytest

import gradefe  # noqa: F401  (x64)
from gradefe.efe import agent, envs
from gradefe.efe.world import BLLWorldModel


def _cfg(**kw):
    base = dict(T=5, K=2, K0=3, n_mc=4, n_filter=4, ep_len=10, learn_every=10, chunk=5, learn_steps=3, batch=2,
                max_episodes=2)
    return agent.Config(**{**base, **kw})


def _model():
    return BLLWorldModel(2, 1, 3, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1)


def test_agent_steps_learn_refilter():
    A = agent.OnlineAgent(_model(), envs.pendulum(), envs.swingup_task("dense"), cfg=_cfg(), enc_hidden=16)
    st = A.init(jax.random.PRNGKey(0))
    ep = A.reset(st, jax.random.PRNGKey(1))
    ep, lg = A.segment(st, ep, jax.random.PRNGKey(2))
    assert int(ep["t"]) == 10 and lg["u"].shape == (10, 1)
    assert np.all(np.abs(np.asarray(lg["u"])) <= 2.0)
    st2, ll = A.learn(st, ep, jax.random.PRNGKey(3))
    assert int(st2["n"]) == 2 and np.isfinite(float(ll["loss_last"]))
    # the new chunks are the episode's data
    np.testing.assert_allclose(st2["Y"][1], ep["y"][5:11])
    ep2 = A.refilter(st2, ep, jax.random.PRNGKey(4))
    assert np.all(np.isfinite(np.asarray(ep2["parts"])))
    st3, ep3, lg3, ll3 = A.run_episode(st2, jax.random.PRNGKey(5))
    assert int(st3["n"]) == 4 and len(ll3) == 1
    assert np.all(np.isfinite(np.asarray(lg3["terms"])[:, 1:3]))


def test_agent_closed_loop_smoke():
    A = agent.OnlineAgent(_model(), envs.pendulum(), envs.swingup_task("dense"), cfg=_cfg(), enc_hidden=16)
    st = A.init(jax.random.PRNGKey(0))
    st, ep, lg, ll = A.run_episode(st, jax.random.PRNGKey(5))
    assert ep["q"]["K"].shape == (5, 1, 2)
    assert np.all(np.abs(np.asarray(lg["u"])) <= 2.0)
    assert np.all(np.isfinite(np.asarray(lg["terms"])))


def test_agent_learned_noise_smoke():
    """Two episodes with two learning events each on the sparse task: a full, positive definite Σ_x."""
    m = _model()
    A = agent.OnlineAgent(m, envs.pendulum(), envs.swingup_task("sparse"), cfg=_cfg(learn_every=5), enc_hidden=16)
    st = A.init(jax.random.PRNGKey(0))
    st, ep, lg, ll = A.run_episode(st, jax.random.PRNGKey(5))
    st, ep, lg, ll = A.run_episode(st, jax.random.PRNGKey(6))
    assert int(st["n"]) == 4 and len(ll) == 2
    S = np.asarray(m.Sigma_x(st["params"]))
    assert np.all(np.linalg.eigvalsh(S) > 0) and abs(S[0, 1]) > 0
    assert np.all(np.isfinite(np.asarray(lg["terms"])))


def test_learn_buffer_capacity_is_enforced():
    """A learning event that does not fit in the buffer (max_episodes · ep_len / chunk chunks) raises instead of
    dropping the data."""
    A = agent.OnlineAgent(_model(), envs.pendulum(), envs.swingup_task("dense"), cfg=_cfg(max_episodes=1),
                          enc_hidden=16)
    st = A.init(jax.random.PRNGKey(0))
    st, ep, _, _ = A.run_episode(st, jax.random.PRNGKey(1))         # fills the buffer exactly
    assert int(st["n"]) == A.cap == 2
    with pytest.raises(ValueError, match="buffer full"):
        A.run_episode(st, jax.random.PRNGKey(2))
    with pytest.raises(ValueError, match="buffer full"):
        A.learn(st, ep, jax.random.PRNGKey(3))

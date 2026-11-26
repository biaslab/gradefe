"""Scaled epistemic terms: ℓ = −log p̂ + β·(dyn + amb + nov). β = 1 must be the default agent bit for bit and β = 0
the preference-only agent."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gradefe  # noqa: F401  (x64)
from gradefe.efe import agent, envs, imagine
from gradefe.efe.objective import ALL_TERMS, beta_terms, step_cost, step_terms
from gradefe.efe.world import BLLWorldModel


def _model():
    return BLLWorldModel(2, 1, 3, k_phi=8, k_psi=8, hidden=16, sigma_x=0.1)


def test_beta_terms_spec_and_step_cost():
    assert beta_terms(0.3) == ("pref", ("dyn", 0.3), ("amb", 0.3), ("nov", 0.3))
    m = _model()
    p = m.init(jax.random.PRNGKey(0))
    task = envs.swingup_task("sparse")
    xp, u, x, y = jnp.array([0.3, -0.2]), jnp.array([0.5]), jnp.array([0.1, 0.4]), jnp.array([0.2, -0.9, 0.3])
    c = lambda terms: step_cost(m, p, task, xp, u, x, y, terms)  # noqa: E731
    assert np.array_equal(np.asarray(c(beta_terms(1.0))), np.asarray(c(ALL_TERMS)))
    assert np.array_equal(np.asarray(c(beta_terms(0.0))), np.asarray(c(("pref",))))
    t = step_terms(m, p, task, xp, u, x, y)
    epi = t["dyn"] + t["amb"] + t["nov"]
    for b in (0.1, 3.0, 10.0):
        np.testing.assert_allclose(c(beta_terms(b)), t["pref"] + b * epi, rtol=1e-12)
    with pytest.raises(ValueError):
        c(("pref", ("foo", 1.0)))


@pytest.mark.parametrize("fast", [False, True])
def test_beta_rollout_closed_and_plan_equivalence(fast):
    m = _model()
    p = m.init(jax.random.PRNGKey(0))
    task = envs.swingup_task("sparse")
    q = imagine.init_q(6, 1, 2)
    x0, key = jnp.array([0.1, -0.3]), jax.random.PRNGKey(3)
    r = lambda terms: np.asarray(imagine.rollout(m, p, task, q, x0, key, 2.0, 8, terms, fast=fast))  # noqa: E731
    assert np.array_equal(r(beta_terms(1.0)), r(ALL_TERMS))
    assert np.array_equal(r(beta_terms(0.0)), r(("pref",)))
    pl = lambda terms: imagine.plan(m, p, task, q, x0, key, 4, 2.0, n_mc=8, terms=terms, fast=fast,  # noqa: E731
                                    n_starts=2)
    for a, b in ((beta_terms(1.0), ALL_TERMS), (beta_terms(0.0), ("pref",))):
        (qa, Fa), (qb, Fb) = pl(a), pl(b)
        assert np.array_equal(np.asarray(Fa), np.asarray(Fb))
        for k in qa:
            assert np.array_equal(np.asarray(qa[k]), np.asarray(qb[k]))


def test_beta_agent_episode_bitwise():
    """Whole online agent: one episode with two learning events gives identical actions, F, plan terms and
    parameters."""
    cfg = agent.Config(T=5, K=2, K0=3, n_mc=4, n_filter=4, ep_len=10, learn_every=5, chunk=5,
                       learn_steps=3, batch=2, max_episodes=2)

    def run(terms):
        A = agent.OnlineAgent(_model(), envs.pendulum(), envs.swingup_task("sparse"), terms, cfg, enc_hidden=16)
        st = A.init(jax.random.PRNGKey(0))
        st, ep, lg, _ = A.run_episode(st, jax.random.PRNGKey(5))
        return st, lg

    for a, b in ((beta_terms(1.0), ALL_TERMS), (beta_terms(0.0), ("pref",))):
        (sa, la), (sb, lb) = run(a), run(b)
        for k in ("u", "F", "terms", "s"):
            assert np.array_equal(np.asarray(la[k]), np.asarray(lb[k])), k
        for x, y in zip(jax.tree.leaves(sa["params"]), jax.tree.leaves(sb["params"])):
            assert np.array_equal(np.asarray(x), np.asarray(y))
    # and β does change the agent
    (_, l3), (_, l1) = run(beta_terms(3.0)), run(ALL_TERMS)
    assert not np.array_equal(np.asarray(l3["F"]), np.asarray(l1["F"]))

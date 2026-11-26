"""Acrobot, the narrow cart-pole preference, and the problem table (gradefe/problems.py)."""
import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401
from gradefe import problems as PB
from gradefe.efe import envs

FLOOR = np.log(1e-3)


def obs_noiseless(env, s):
    return env.observe(s, jax.random.PRNGKey(0))


def ok(kind, s):
    """Success indicator of problems.success_row for one state s [d_s]."""
    return PB.success_row(kind, np.asarray(s)[None])["success_frac"] == 1.0


def rand_policies(env, n, ep_len, key):
    """True-state trajectories [n, ep_len, d_s] under zero, iid-uniform, held-uniform (10 steps) and held bang-bang
    (±u_max, 10 steps) action sequences; s_0 from env.reset."""
    d_u, um = env.d_u, env.u_max

    def roll(us, k):
        k0, k1 = jax.random.split(k)
        s0 = env.reset(k0)

        def body(s, a):
            u, kk = a
            s = env.step(s, u, kk)
            return s, s
        return jax.lax.scan(body, s0, (us, jax.random.split(k1, ep_len)))[1]

    def held(k, bang):
        nh = -(-ep_len // 10)
        if bang:
            v = um * jnp.sign(jax.random.uniform(k, (nh, d_u), minval=-1, maxval=1))
        else:
            v = jax.random.uniform(k, (nh, d_u), minval=-um, maxval=um)
        return jnp.repeat(v, 10, axis=0)[:ep_len]

    ka, kb = jax.random.split(key)
    pol = {"zero": lambda k: jnp.zeros((ep_len, d_u)),
           "uniform": lambda k: jax.random.uniform(k, (ep_len, d_u), minval=-um, maxval=um),
           "held10_uniform": lambda k: held(k, False),
           "held10_bangbang": lambda k: held(k, True)}
    out = {}
    for i, (name, f) in enumerate(pol.items()):
        ks = jax.random.split(jax.random.fold_in(ka, i), n)
        kp = jax.random.split(jax.random.fold_in(kb, i), n)
        out[name] = jax.jit(jax.vmap(roll))(jax.vmap(f)(kp), ks)
    return out


# ------------------------------------------------------------------ acrobot
def test_acrobot_shapes_reset_clip():
    env = envs.acrobot()
    assert (env.d_s, env.d_u, env.d_y, env.u_max) == (4, 1, 6, 1.0)
    for i in range(10):
        s = env.reset(jax.random.PRNGKey(i))
        assert s.shape == (4,) and float(jnp.abs(s).max()) <= 0.1
    y = env.observe(s, jax.random.PRNGKey(1))
    assert y.shape == (6,)
    env0 = envs.acrobot(sigma_w=0.0)
    s = jnp.array([0.3, -0.2, 0.5, 1.0])
    k = jax.random.PRNGKey(0)
    assert jnp.allclose(env0.step(s, jnp.array([7.0]), k), env0.step(s, jnp.array([1.0]), k))
    assert not jnp.allclose(env0.step(s, jnp.array([0.5]), k), env0.step(s, jnp.array([1.0]), k))
    # velocity clips and angle wrap
    s2 = env0.step(jnp.array([3.1, 3.1, 30.0, 40.0]), jnp.zeros(1), k)
    assert -jnp.pi <= s2[0] < jnp.pi and -jnp.pi <= s2[1] < jnp.pi
    assert abs(float(s2[2])) <= 4 * np.pi + 1e-5 and abs(float(s2[3])) <= 9 * np.pi + 1e-5


def test_acrobot_energy_conserved_without_torque():
    env = envs.acrobot(sigma_w=0.0, clip=False)
    s = jnp.array([1.0, 0.5, 0.0, 0.0])
    E0 = float(envs.acrobot_energy(s))
    Es = []
    for t in range(100):  # 20 s
        s = env.step(s, jnp.zeros(1), jax.random.PRNGKey(t))
        Es.append(float(envs.acrobot_energy(s)))
    assert np.max(np.abs(np.array(Es) - E0)) < 0.05 * abs(E0) + 0.05


def test_acrobot_hanging_stable_upright_unstable():
    env = envs.acrobot(sigma_w=0.0)
    s = jnp.zeros(4)
    for t in range(50):
        s = env.step(s, jnp.zeros(1), jax.random.PRNGKey(t))
    assert float(jnp.abs(s).max()) < 1e-6 and float(envs.acrobot_height(s)) < -1.99
    s = jnp.array([np.pi - 0.01, 0.0, 0.0, 0.0])
    for t in range(30):
        s = env.step(s, jnp.zeros(1), jax.random.PRNGKey(t))
    assert float(envs.acrobot_height(s)) < 1.0      # falls from upright


def test_acrobot_task_matches_height():
    env, task = envs.acrobot(sigma_y=0.0), envs.acrobot_task()
    for th1, th2 in [(0.0, 0.0), (np.pi, 0.0), (2.0, 0.5), (-1.0, 2.5)]:
        s = jnp.array([th1, th2, 0.0, 0.0])
        h = float(envs.acrobot_height(s))
        y = obs_noiseless(env, s)
        assert abs(float(-y[0] - (y[0] * y[2] - y[1] * y[3])) - h) < 1e-5
        lp = float(task.log_pref(y))
        if h > 1.0:
            assert lp > -1e-2
        if h < 0.5:
            assert abs(lp - FLOOR) < 1e-3
    assert ok("acrobot", [np.pi, 0.0, 0.0, 0.0])


# ------------------------------------------------------------------ cart-pole narrow
def test_cp_narrow_task():
    env, task = envs.cartpole_swingup(sigma_y=0.0), envs.cartpole_narrow_task()
    lp = lambda s: float(task.log_pref(obs_noiseless(env, jnp.asarray(s))))  # noqa: E731
    assert lp([0.0, 0.0, 0.0, 0.0]) > -1e-2                    # balanced upright, centred
    assert abs(lp([0.0, 0.0, np.pi, 0.0]) - FLOOR) < 1e-3      # hanging
    assert abs(lp([1.0, 0.0, 0.0, 0.0]) - FLOOR) < 1e-3        # upright but off centre
    assert abs(lp([0.0, 0.0, 0.5, 0.0]) - FLOOR) < 1e-3        # 0.5 rad off upright
    assert abs(lp([0.0, 0.0, 0.0, 5.0]) - FLOOR) < 1e-3        # spinning through upright
    assert ok("cp_narrow", [0.2, 0.0, 0.1, 0.0])
    assert not ok("cp_narrow", [0.4, 0.0, 0.1, 0.0])


# ------------------------------------------------------------------ random-policy check, problem table
def test_zero_and_random_policies_rarely_succeed():
    for p in ("cp_narrow", "acrobot"):
        env, task = PB.env_task(p)
        kind = PB.kind(p)
        T = rand_policies(env, 64, PB.ep_len(p), jax.random.PRNGKey(1))
        for name, S in T.items():
            rows = [PB.success_row(kind, s) for s in np.asarray(S)]
            frac = np.mean([PB.success_of(kind, [r]) for r in rows])
            if name in ("zero", "uniform"):
                assert frac == 0.0, (p, name, frac)
            elif kind != "acrobot" or name != "held10_bangbang":
                assert frac <= 0.1, (p, name, frac)


def test_problem_table():
    for p in PB.PROBLEMS:
        env, task = PB.env_task(p)
        assert PB.ep_len(p) % 100 == 0
        y = env.observe(env.reset(jax.random.PRNGKey(0)), jax.random.PRNGKey(1))
        assert np.isfinite(float(task.log_pref(y)))

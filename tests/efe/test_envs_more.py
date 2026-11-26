import jax
import jax.numpy as jnp
import numpy as np

import gradefe  # noqa: F401
from gradefe import problems as PB
from gradefe.efe import envs


def rollout(env, policy, s0, n, key):
    """Trajectory s_1..s_n under u = policy(s) (lax.scan)."""
    def body(s, k):
        s = env.step(s, policy(s), k)
        return s, s
    _, traj = jax.lax.scan(body, s0, jax.random.split(key, n))
    return traj


def ok(kind, s):
    """Per-state success indicator of problems.success_row for states s [..., d_s]."""
    s = np.atleast_2d(np.asarray(s))
    return np.array([PB.success_row(kind, r[None])["success_frac"] == 1.0 for r in s])


# ------------------------------------------------------------------ mountain car
def test_mc_shapes_reset_clip():
    env = envs.mountain_car_continuous()
    assert (env.d_s, env.d_u, env.d_y) == (2, 1, 2)
    for i in range(20):
        s = env.reset(jax.random.PRNGKey(i))
        assert s.shape == (2,) and -0.6 <= float(s[0]) <= -0.4 and float(s[1]) == 0.0
    y = env.observe(s, jax.random.PRNGKey(1))
    assert y.shape == (2,) and jnp.allclose(y, jnp.array([s[0], 0.0]), atol=0.05)
    env0 = envs.mountain_car_continuous(sigma_w=0.0)
    s = jnp.array([-0.5, 0.0])
    k = jax.random.PRNGKey(0)
    assert jnp.allclose(env0.step(s, jnp.array([5.0]), k), env0.step(s, jnp.array([1.0]), k))
    assert jnp.allclose(env0.step(s, -7.0, k), env0.step(s, -1.0, k))


def test_mc_left_wall_inelastic_and_vmax():
    env = envs.mountain_car_continuous(sigma_w=0.0)
    s = env.step(jnp.array([-1.19, -0.05]), jnp.array([-1.0]), jax.random.PRNGKey(0))
    assert float(s[0]) == envs.MC_X_MIN and float(s[1]) == 0.0
    traj = rollout(env, lambda s: jnp.sign(s[1]) + (s[1] == 0), jnp.array([-0.5, 0.0]), 300,
                   jax.random.PRNGKey(0))
    assert float(jnp.max(jnp.abs(traj[:, 1]))) <= envs.MC_V_MAX + 1e-9


def test_mc_zero_action_stays_in_valley():
    env = envs.mountain_car_continuous()
    traj = rollout(env, lambda s: jnp.zeros(1), jnp.array([-0.5, 0.0]), 1000, jax.random.PRNGKey(0))
    assert float(traj[:, 0].max()) < -0.2 and float(traj[:, 0].min()) > -0.9


def test_mc_full_throttle_needs_momentum():
    env = envs.mountain_car_continuous()
    for x0 in (-0.6, -0.5, -0.4):
        traj = rollout(env, lambda s: jnp.ones(1), jnp.array([x0, 0.0]), 1000, jax.random.PRNGKey(1))
        assert not ok("mc", traj).any()
        assert float(traj[:, 0].max()) < 0.3       # stalls well short of the goal


def test_mc_energy_pumping_reaches_goal():
    env = envs.mountain_car_continuous()
    pump = lambda s: jnp.where(s[1] >= 0, 1.0, -1.0)[None]  # noqa: E731
    for i, x0 in enumerate((-0.6, -0.5, -0.4)):
        traj = rollout(env, pump, jnp.array([x0, 0.0]), 300, jax.random.PRNGKey(i))
        assert ok("mc", traj).any()


def test_mc_task():
    t = envs.mountain_car_task("sparse")
    assert abs(float(t.log_pref(jnp.array([0.45, 0.3]))) - np.log(1 + 1e-3)) < 1e-9
    assert abs(float(t.log_pref(jnp.array([-0.5, 0.0]))) - np.log(1e-3)) < 1e-9
    assert jnp.allclose(jax.grad(t.log_pref)(jnp.array([-0.5, 0.0])), 0.0)
    assert ok("mc", [0.46, 0.0]).all() and not ok("mc", [0.44, 0.0]).any()


# ------------------------------------------------------------------ cart-pole
def test_cp_shapes_reset_clip():
    env = envs.cartpole_swingup()
    assert (env.d_s, env.d_u, env.d_y) == (4, 1, 5)
    s = env.reset(jax.random.PRNGKey(0))
    assert s.shape == (4,) and abs(float(s[0])) < 0.3 and abs(abs(float(s[2])) - np.pi) < 0.3
    assert not ok("upright_cp", s).any()
    y = env.observe(s, jax.random.PRNGKey(1))
    assert y.shape == (5,) and float(y[2]) < -0.9
    env0 = envs.cartpole_swingup(sigma_w=0.0)
    k = jax.random.PRNGKey(0)
    s = jnp.array([0.0, 0.0, 0.5, 0.0])
    assert jnp.allclose(env0.step(s, jnp.array([3.0]), k), env0.step(s, jnp.array([1.0]), k))
    assert not jnp.allclose(env0.step(s, jnp.array([0.5]), k), env0.step(s, jnp.array([1.0]), k))


def test_cp_energy_conserved_without_force():
    env = envs.cartpole_swingup(dt=0.002, sigma_w=0.0)
    s0 = jnp.array([0.0, 0.3, 2.0, 1.0])
    traj = rollout(env, lambda s: jnp.zeros(1), s0, 1000, jax.random.PRNGKey(0))   # 2 s, no wall hit
    assert float(jnp.abs(traj[:, 0]).max()) < envs.CP_X_LIM
    E = jax.vmap(envs.cartpole_energy)(traj)
    E0 = envs.cartpole_energy(s0)
    swing = 2 * 0.1 * 9.8 * 0.5                     # potential energy range m g l · 2
    assert float(jnp.abs(E - E0).max()) < 0.01 * swing
    # momentum along the track is conserved too (no horizontal external force)
    p = lambda s: 1.1 * s[1] + 0.1 * 0.5 * s[3] * jnp.cos(s[2])  # noqa: E731
    assert float(jnp.abs(jax.vmap(p)(traj) - p(s0)).max()) < 0.01 * float(p(s0))


def test_cp_upright_unstable_hanging_stable():
    env = envs.cartpole_swingup(sigma_w=0.0)
    traj = rollout(env, lambda s: jnp.zeros(1), jnp.array([0.0, 0.0, 0.01, 0.0]), 60, jax.random.PRNGKey(0))
    assert ok("upright_cp", traj[0]).all() and not ok("upright_cp", traj[-1]).any()
    traj = rollout(env, lambda s: jnp.zeros(1), jnp.array([0.0, 0.0, np.pi - 0.01, 0.0]), 60,
                   jax.random.PRNGKey(0))
    assert float(jnp.abs(jnp.cos(traj[:, 2]) + 1).max()) < 1e-3


def test_cp_track_wall():
    env = envs.cartpole_swingup(sigma_w=0.0)
    traj = rollout(env, lambda s: jnp.ones(1), env.reset(jax.random.PRNGKey(0)), 200, jax.random.PRNGKey(0))
    assert float(jnp.abs(traj[:, 0]).max()) <= envs.CP_X_LIM + 1e-9
    assert float(traj[-1, 0]) == envs.CP_X_LIM


def test_cp_tasks():
    up = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0])
    down = jnp.array([0.0, 0.0, -1.0, 0.0, 0.0])
    d, sp = envs.cartpole_task("dense"), envs.cartpole_task("sparse")
    assert float(d.log_pref(up)) == 0.0 and float(d.log_pref(down)) == -6.0
    assert float(d.log_pref(up.at[0].set(1.0))) == -0.5
    assert abs(float(sp.log_pref(up)) - np.log(1 + 1e-3)) < 1e-9
    assert abs(float(sp.log_pref(down)) - np.log(1e-3)) < 1e-9
    assert ok("upright_cp", [1.0, 0.0, 0.1, 3.0]).all()

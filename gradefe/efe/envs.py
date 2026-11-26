"""Environments and preferences of the paper. Every environment is a functional JAX environment (api.Env) that adds
small process noise to its velocities and Gaussian noise to its observations; the agent sees only y. Tasks are
preferences on y (api.Task)."""
import jax
import jax.numpy as jnp

from .api import Env, Task


# ------------------------------------------------------------------ pendulum
def pendulum(dt=0.05, g=10.0, m=1.0, l=1.0, u_max=2.0, w_max=8.0,
             sigma_w=0.02, sigma_y=0.01, w_scale=8.0):
    """Gym-style torque-limited pendulum, θ = 0 upright, starts hanging (θ = π).

    s = (θ, ω). Semi-implicit Euler as in Gym, plus process noise σ_w·√dt on ω.
    y = (cos θ, sin θ, ω / w_scale) + N(0, σ_y² I). Swing-up needs pumping: u_max < m g l / 2.
    """

    def reset(key):
        k1, k2 = jax.random.split(key)
        th = jnp.pi + 0.05 * jax.random.normal(k1)
        w = 0.05 * jax.random.normal(k2)
        return jnp.array([th, w])

    def step(s, u, key):
        th, w = s
        u = jnp.clip(jnp.reshape(u, ()), -u_max, u_max)
        w = w + (3 * g / (2 * l) * jnp.sin(th) + 3.0 / (m * l**2) * u) * dt
        w = w + sigma_w * jnp.sqrt(dt) * jax.random.normal(key)
        w = jnp.clip(w, -w_max, w_max)
        th = th + w * dt
        th = jnp.mod(th + jnp.pi, 2 * jnp.pi) - jnp.pi
        return jnp.array([th, w])

    def observe(s, key):
        th, w = s
        y = jnp.array([jnp.cos(th), jnp.sin(th), w / w_scale])
        return y + sigma_y * jax.random.normal(key, (3,))

    return Env(d_s=2, d_u=1, d_y=3, reset=reset, step=step, observe=observe, u_max=u_max)


def swingup_task(kind="dense", kappa=3.0, width=0.1, floor=1e-3, w_pref=0.5):
    """Preference over y = (cos θ, sin θ, ω/8).

    dense:  log p̂ = κ (y0 - 1) - y2² / (2 w_pref²)          (gradient everywhere)
    sparse: log p̂ = log(floor + exp(-(1 - y0)² / (2 width²)))   (flat away from upright)
    """
    if kind == "dense":
        def log_pref(y):
            return kappa * (y[0] - 1.0) - y[2] ** 2 / (2 * w_pref**2)
    elif kind == "sparse":
        def log_pref(y):
            return jnp.log(floor + jnp.exp(-((1.0 - y[0]) ** 2) / (2 * width**2)))
    else:
        raise ValueError(kind)
    return Task(log_pref=log_pref)


# ------------------------------------------------------------------ mountain car (Gym continuous)
MC_X_MIN, MC_X_MAX, MC_V_MAX, MC_GOAL = -1.2, 0.6, 0.07, 0.45


def mountain_car_continuous(power=0.0015, gravity=0.0025, u_max=1.0, sigma_w=5e-5, sigma_y=0.01,
                            v_scale=MC_V_MAX):
    """Gym MountainCarContinuous-v0 dynamics (Moore 1990; gymnasium classic_control).

    s = (x, v). One env step = one Gym step (explicit dt = 1 Gym step; Gym's equations carry
    the step length inside `power` and `gravity`). Per step, exactly as Gym:
        u  ← clip(u, −1, 1)                                         (Gym: action ∈ [−1, 1])
        v' = clip(v + u·power − gravity·cos(3x) + σ_w ε, −0.07, 0.07)   (power 0.0015, gravity 0.0025)
        x' = clip(x + v', −1.2, 0.6)
        v' = 0  if x' = −1.2 and v' < 0                              (inelastic left wall, Gym)
    The right bound 0.6 is a plain position clip as in Gym (Gym ends the episode at x ≥ 0.45;
    here there is no reset, the agent may pass the goal). σ_w (velocity units / step, ≈ 0.07%
    of v_max) is the only addition to Gym: small process noise, comparable to the pendulum.
    Start (Gym): x0 ~ U(−0.6, −0.4), v0 = 0.
    y = (x, v / 0.07) + N(0, σ_y² I), σ_y = 0.01.
    Full throttle (0.0015) < max gravity pull (0.0025): the car cannot drive straight up and must
    build momentum by rocking.
    """

    def reset(key):
        return jnp.array([jax.random.uniform(key, minval=-0.6, maxval=-0.4), 0.0])

    def step(s, u, key):
        x, v = s
        u = jnp.clip(jnp.reshape(u, ()), -u_max, u_max)
        v = v + u * power - gravity * jnp.cos(3 * x) + sigma_w * jax.random.normal(key)
        v = jnp.clip(v, -MC_V_MAX, MC_V_MAX)
        x = jnp.clip(x + v, MC_X_MIN, MC_X_MAX)
        v = jnp.where((x <= MC_X_MIN) & (v < 0), 0.0, v)
        return jnp.array([x, v])

    def observe(s, key):
        y = jnp.array([s[0], s[1] / v_scale])
        return y + sigma_y * jax.random.normal(key, (2,))

    return Env(d_s=2, d_u=1, d_y=2, reset=reset, step=step, observe=observe, u_max=u_max)


def mountain_car_task(kind="sparse", goal=MC_GOAL, width=0.05, floor=1e-3):
    """Preference on the position dim of y = (x, v/0.07).

    sparse: log p̂(y) = log(floor + exp(−(y0 − goal)² / (2 width²))), goal 0.45 (Gym), width 0.05;
            flat (= log floor) elsewhere, velocity dim ignored.
    """
    if kind != "sparse":
        raise ValueError(kind)

    def log_pref(y):
        return jnp.log(floor + jnp.exp(-((y[0] - goal) ** 2) / (2 * width**2)))

    return Task(log_pref=log_pref)


# ------------------------------------------------------------------ cart-pole swing-up
CP_X_LIM = 2.4


def cartpole_swingup(dt=0.05, gravity=9.8, masscart=1.0, masspole=0.1, length=0.5, force_max=10.0,
                     u_max=1.0, x_lim=CP_X_LIM, sigma_w=0.02, sigma_y=0.01, s0_std=0.05,
                     xd_scale=2.0, w_scale=8.0):
    """Cart-pole (Barto, Sutton & Anderson 1983; Gym CartPole-v1 equations), swing-up variant.

    s = (x, ẋ, θ, θ̇), θ = 0 upright, θ ∈ [−π, π). Gym parameters: gravity 9.8, masscart 1.0,
    masspole 0.1, length 0.5 (half pole length, uniform thin rod), force = u·force_max with
    force_max 10 (Gym force_mag) and u ∈ [−1, 1] continuous (clipped). Gym equations:
        temp = (F + m l θ̇² sinθ) / (M + m)
        θ̈    = (g sinθ − cosθ·temp) / (l (4/3 − m cos²θ / (M + m)))
        ẍ    = temp − m l θ̈ cosθ / (M + m)
    integrated with Gym's 'semi-implicit euler' option (velocities first, then positions; bounded
    energy error, unlike explicit Euler), dt = 0.05 (Gym tau = 0.02; 0.05 matches the pendulum).
    Process noise σ_w √dt ε on ẋ and θ̇ (as the pendulum).
    Start HANGING: x ~ N(0, s0_std²), θ ~ π + N(0, s0_std²), ẋ, θ̇ ~ N(0, s0_std²).
    Track limits |x| ≤ 2.4 (Gym x_threshold) without reset: an inelastic wall. When the cart would
    leave the track it is placed at the wall and stopped (ẋ → 0); the impulse acts at the pivot, so
    the pole's angular momentum about the pivot is conserved: θ̇ += 3 cosθ ẋ / (4 l) (thin rod,
    I_pivot = 4/3 m l²). Choice: physically consistent stop, no reward/termination at the wall.
    y = (x, ẋ / 2, cos θ, sin θ, θ̇ / 8) + N(0, σ_y² I), σ_y = 0.01 (scales: ẋ ~ ±2 m/s, peak θ̇
    from a full swing √(3g/l) ≈ 7.7 rad/s).
    """
    mt = masscart + masspole
    pml = masspole * length

    def reset(key):
        e = s0_std * jax.random.normal(key, (4,))
        return jnp.array([0.0, 0.0, jnp.pi, 0.0]) + e

    def step(s, u, key):
        x, xd, th, w = s
        u = jnp.clip(jnp.reshape(u, ()), -u_max, u_max)
        F = u * force_max
        sin, cos = jnp.sin(th), jnp.cos(th)
        temp = (F + pml * w**2 * sin) / mt
        thacc = (gravity * sin - cos * temp) / (length * (4.0 / 3.0 - masspole * cos**2 / mt))
        xacc = temp - pml * thacc * cos / mt
        n = sigma_w * jnp.sqrt(dt) * jax.random.normal(key, (2,))
        xd = xd + xacc * dt + n[0]
        w = w + thacc * dt + n[1]
        x = x + xd * dt
        th = th + w * dt
        hit = (jnp.abs(x) > x_lim) & (x * xd > 0)
        w = jnp.where(hit, w + 3.0 * jnp.cos(th) * xd / (4.0 * length), w)
        xd = jnp.where(hit, 0.0, xd)
        x = jnp.clip(x, -x_lim, x_lim)
        th = jnp.mod(th + jnp.pi, 2 * jnp.pi) - jnp.pi
        return jnp.array([x, xd, th, w])

    def observe(s, key):
        x, xd, th, w = s
        y = jnp.array([x, xd / xd_scale, jnp.cos(th), jnp.sin(th), w / w_scale])
        return y + sigma_y * jax.random.normal(key, (5,))

    return Env(d_s=4, d_u=1, d_y=5, reset=reset, step=step, observe=observe, u_max=u_max)


def cartpole_energy(s, gravity=9.8, masscart=1.0, masspole=0.1, length=0.5):
    """Total mechanical energy of the Gym cart-pole (thin rod, half length l, I_cm = m l²/3):
    E = ½(M+m)ẋ² + m l ẋ θ̇ cosθ + ½·(4/3) m l² θ̇² + m g l cosθ."""
    x, xd, th, w = s
    return (0.5 * (masscart + masspole) * xd**2 + masspole * length * xd * w * jnp.cos(th)
            + 0.5 * (4.0 / 3.0) * masspole * length**2 * w**2 + masspole * gravity * length * jnp.cos(th))


def cartpole_task(kind="dense", kappa=3.0, sigma_x=1.0, width=0.1, floor=1e-3):
    """Preference over y = (x, ẋ/2, cos θ, sin θ, θ̇/8).

    dense:  log p̂ = κ (y2 − 1) − y0² / (2 σ_x²)                  (κ 3, σ_x 1 m: upright, centred)
    sparse: log p̂ = log(floor + exp(−(1 − y2)² / (2 width²)))     (flat away from upright)
    """
    if kind == "dense":
        def log_pref(y):
            return kappa * (y[2] - 1.0) - y[0] ** 2 / (2 * sigma_x**2)
    elif kind == "sparse":
        def log_pref(y):
            return jnp.log(floor + jnp.exp(-((1.0 - y[2]) ** 2) / (2 * width**2)))
    else:
        raise ValueError(kind)
    return Task(log_pref=log_pref)


# ------------------------------------------------------------------ cart-pole, narrow sparse
CP_NARROW_WIDTH, CP_NARROW_SIGMA_X, CP_NARROW_SIGMA_W, CP_NARROW_X_TOL = 0.02, 0.1, 0.1, 0.3


def cartpole_narrow_task(width=CP_NARROW_WIDTH, sigma_x=CP_NARROW_SIGMA_X, sigma_w=CP_NARROW_SIGMA_W, floor=1e-3):
    """Narrow sparse preference over the cart-pole y = (x, ẋ/2, cos θ, sin θ, θ̇/8): balanced upright AND centred.

        log p̂(y) = log(floor + exp(−(1 − y2)² / (2 width²) − y0² / (2 σ_x²) − y4² / (2 σ_w²)))

    width 0.02 on 1 − cos θ, σ_x 0.1 m on x, σ_w 0.1 on θ̇/8 (0.8 rad/s). The bump exceeds the floor only for
    |θ| < 0.39 rad, |x| < 0.37 m and |θ̇| < 3 rad/s (each term alone); flat (= log floor) elsewhere.
    The θ̇ term: without it a uniform-random policy passes through upright-and-centred in 24% of 400-step
    episodes (the 0.1 kg pole is flung over by the 10 N force); with it, 9%.
    """
    def log_pref(y):
        return jnp.log(floor + jnp.exp(-((1.0 - y[2]) ** 2) / (2 * width**2) - y[0] ** 2 / (2 * sigma_x**2)
                                       - y[4] ** 2 / (2 * sigma_w**2)))

    return Task(log_pref=log_pref)


# ------------------------------------------------------------------ acrobot (continuous torque)
AB_V1_MAX, AB_V2_MAX, AB_LINE = 4 * jnp.pi, 9 * jnp.pi, 1.0


def acrobot_dsdt(s, a, m1=1.0, m2=1.0, l1=1.0, lc1=0.5, lc2=0.5, I1=1.0, I2=1.0, g=9.8):
    """Acrobot equations of motion, Sutton & Barto (1998) 'book' version, exactly as Gym Acrobot-v1
    (gymnasium classic_control/acrobot.py, _dsdt). s = (θ1, θ2, θ̇1, θ̇2), θ1 = 0 hanging down, θ2 relative
    to link 1; a = torque on the second (elbow) joint."""
    th1, th2, dth1, dth2 = s
    d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * jnp.cos(th2)) + I1 + I2
    d2 = m2 * (lc2**2 + l1 * lc2 * jnp.cos(th2)) + I2
    phi2 = m2 * lc2 * g * jnp.cos(th1 + th2 - jnp.pi / 2.0)
    phi1 = (-m2 * l1 * lc2 * dth2**2 * jnp.sin(th2) - 2 * m2 * l1 * lc2 * dth2 * dth1 * jnp.sin(th2)
            + (m1 * lc1 + m2 * l1) * g * jnp.cos(th1 - jnp.pi / 2) + phi2)
    ddth2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * dth1**2 * jnp.sin(th2) - phi2) / (m2 * lc2**2 + I2 - d2**2 / d1)
    ddth1 = -(d2 * ddth2 + phi1) / d1
    return jnp.array([dth1, dth2, ddth1, ddth2])


def acrobot_energy(s, m1=1.0, m2=1.0, l1=1.0, lc1=0.5, lc2=0.5, I1=1.0, I2=1.0, g=9.8):
    """Total mechanical energy of the acrobot model above (kinetic ½ q̇ᵀ M q̇ with the same d1, d2; potential
    with height measured upwards, θ1 = 0 hanging)."""
    th1, th2, dth1, dth2 = s
    d1 = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * jnp.cos(th2)) + I1 + I2
    d2 = m2 * (lc2**2 + l1 * lc2 * jnp.cos(th2)) + I2
    d3 = m2 * lc2**2 + I2
    T = 0.5 * (d1 * dth1**2 + 2 * d2 * dth1 * dth2 + d3 * dth2**2)
    V = -m1 * g * lc1 * jnp.cos(th1) - m2 * g * (l1 * jnp.cos(th1) + lc2 * jnp.cos(th1 + th2))
    return T + V


def acrobot_height(s):
    """Tip height above the pivot (Gym's termination quantity): −cos θ1 − cos(θ1 + θ2) ∈ [−2, 2]."""
    return -jnp.cos(s[0]) - jnp.cos(s[0] + s[1])


def acrobot(dt=0.2, u_max=1.0, sigma_w=0.02, sigma_y=0.01, s0_range=0.1, clip=True):
    """Acrobot swing-up (Sutton 1996; Sutton & Barto 1998; Gym Acrobot-v1) with a CONTINUOUS bounded torque.

    Gym Acrobot-v1 parameters: link lengths 1, masses 1, centres of mass 0.5, moments of inertia 1, g 9.8,
    dt 0.2, velocity limits |θ̇1| ≤ 4π, |θ̇2| ≤ 9π; one RK4 step over dt with the torque held constant (Gym's
    rk4 with t = [0, dt]); angles wrapped to [−π, π) after each step, velocities clipped (Gym).
    Departures from Gym: (i) the torque is continuous, u ∈ [−1, 1] (clipped), instead of {−1, 0, 1} (same
    bound); (ii) process noise σ_w √dt ε on both angular velocities after the RK4 step (as the other envs);
    (iii) no termination: the episode has a fixed length.
    Start (Gym): all four state components ~ U(−0.1, 0.1) (hanging, nearly at rest).
    y = (cos θ1, sin θ1, cos θ2, sin θ2, θ̇1 / 4π, θ̇2 / 9π) + N(0, σ_y² I), σ_y 0.01 (Gym's observation with
    the velocities scaled by their limits).
    """

    def reset(key):
        return jax.random.uniform(key, (4,), minval=-s0_range, maxval=s0_range)

    def step(s, u, key):
        a = jnp.clip(jnp.reshape(u, ()), -u_max, u_max)
        f = lambda z: acrobot_dsdt(z, a)  # noqa: E731
        k1 = f(s)
        k2 = f(s + dt / 2.0 * k1)
        k3 = f(s + dt / 2.0 * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        s = s + jnp.concatenate([jnp.zeros(2), sigma_w * jnp.sqrt(dt) * jax.random.normal(key, (2,))])
        if not clip:
            return s
        th = jnp.mod(s[:2] + jnp.pi, 2 * jnp.pi) - jnp.pi
        dth1 = jnp.clip(s[2], -AB_V1_MAX, AB_V1_MAX)
        dth2 = jnp.clip(s[3], -AB_V2_MAX, AB_V2_MAX)
        return jnp.array([th[0], th[1], dth1, dth2])

    def observe(s, key):
        th1, th2, dth1, dth2 = s
        y = jnp.array([jnp.cos(th1), jnp.sin(th1), jnp.cos(th2), jnp.sin(th2), dth1 / AB_V1_MAX, dth2 / AB_V2_MAX])
        return y + sigma_y * jax.random.normal(key, (6,))

    return Env(d_s=4, d_u=1, d_y=6, reset=reset, step=step, observe=observe, u_max=u_max)


def acrobot_task(line=AB_LINE, width=0.1, floor=1e-3):
    """Sparse preference on the tip height computed from y: h(y) = −y0 − (y0 y2 − y1 y3)
    (= −cos θ1 − cos(θ1 + θ2)).

        log p̂(y) = log(floor + exp(−max(0, line − h)² / (2 width²)))

    line 1.0 (Gym's goal line), width 0.1: maximal (≈ 0) above the line, flat (= log floor) for
    h < line − 0.37 (≈ 0.63), a half-Gaussian edge in between.
    """
    def log_pref(y):
        h = -y[0] - (y[0] * y[2] - y[1] * y[3])
        return jnp.log(floor + jnp.exp(-jnp.maximum(0.0, line - h) ** 2 / (2 * width**2)))

    return Task(log_pref=log_pref)

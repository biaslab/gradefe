"""Planner: gradient descent on F_EFE over a finite horizon, with no value function and no discount.

Action posterior (the free factor), a squashed Gaussian whose mean is affine in the previous state:

    u_t = u_max · tanh(z_t),   z_t ~ N(μ_t + K_t (x_{t−1} − x̄_t), diag σ_t²),   σ_t = σ_max · sigmoid(ρ_t)

σ_max² < 1/2 keeps the density of u_t unimodal, so its mode is unique. The parameters are λ = (μ, ρ, K); x̄_t is a
centring, not a parameter: x̄_1 is the belief mean and x̄_t (t ≥ 2) the stop-gradient Monte Carlo mean of the
simulated x_{t−1}. After every gradient step the centring moves to the new means and μ moves with it,
μ_t += K_t (x̄_t^new − x̄_t^old), so the policy (μ − K x̄, K) is unchanged. A free x̄_t would be redundant with μ_t.

Simulated trajectories follow the constrained family: θ ~ q(θ) once per trajectory, x_t ~ p(· | x_{t−1}, u_t, θ),
y_t ~ p(· | x_t, θ), all reparameterised. On the horizon,

    F_EFE = Σ_t E[ℓ_t] + Σ_t (E log q(u_t | x_{t−1}) − E log p(u_t)) + Σ_t H_q[u_t | x_{t−1}].

The log q term and the policy-entropy correction cancel analytically, and with p(u) uniform on [−u_max, u_max]^d_u
the prior term is the constant T·d_u·log(2 u_max), so the gradient comes from Σ_t E[ℓ_t] alone.

The agent acts with the mode of q(u_1 | x_0) at the belief mean x_0 = x̄_1, where the feedback term vanishes, and
warm-starts the next plan by shifting (μ, ρ, K, x̄) one step.
"""
import jax
import jax.numpy as jnp
import optax

from .objective import ALL_TERMS, check_terms, combine, step_cost

SIGMA_MAX = 0.7  # σ_max² = 0.49 < 1/2


def init_q(T, d_u, d_x, sigma0=0.5):
    """Initial action posterior: μ = 0, σ_t = sigma0, gains K_t = 0 [T, d_u, d_x]."""
    rho0 = jnp.log(sigma0 / (SIGMA_MAX - sigma0))  # sigmoid⁻¹(σ0/σ_max)
    return {"mu": jnp.zeros((T, d_u)), "rho": jnp.full((T, d_u), rho0),
            "K": jnp.zeros((T, d_u, d_x)), "xbar": jnp.zeros((T, d_x))}


def sigma(q_u):
    return SIGMA_MAX * jax.nn.sigmoid(q_u["rho"])


def shift(q_u, sigma0=0.5):
    """Warm start for the next environment step: drop t = 1 and append the initial factor."""
    init = init_q(1, q_u["mu"].shape[1], q_u["K"].shape[2], sigma0)
    init["xbar"] = q_u["xbar"][-1:]       # the appended factor has K = 0, so its centring does not matter
    return {k: jnp.concatenate([q_u[k][1:], init[k]]) for k in q_u}


def recentre(q_u, xbar_new):
    """Move the centring to xbar_new [T, d_x], keeping the policy (μ − K x̄, K) fixed."""
    mu = q_u["mu"] + jnp.einsum("tux,tx->tu", q_u["K"], xbar_new - q_u["xbar"])
    return {**q_u, "mu": mu, "xbar": xbar_new}


def act_mode(q_u, u_max, newton=20):
    """Mode of q(u_1 | x_0) at x_0 = x̄_1. In u = u_max tanh z the density carries the Jacobian
    1/(u_max sech² z), so the mode maximises −(z − μ)²/2σ² + 2 log cosh z, which is unique for σ² < 1/2; Newton's
    method on (z − μ)/σ² − 2 tanh z = 0 from z = μ."""
    mu, s2 = q_u["mu"][0], sigma(q_u)[0] ** 2

    def body(z, _):
        t = jnp.tanh(z)
        return z - ((z - mu) / s2 - 2 * t) / (1 / s2 - 2 * (1 - t**2)), None

    z, _ = jax.lax.scan(body, mu, None, length=newton)
    return u_max * jnp.tanh(z)


def rollout(model, params, task, q_u, x0, key, u_max, n_mc, terms=ALL_TERMS, x0_var=None, full=False, fast=True):
    """n_mc simulated trajectories as one batched scan (the centring x̄ couples them). Per trajectory
    x_0 ~ N(x0, diag x0_var) (or x_0 = x0), θ ~ q(θ), and per step u_t, x_t, y_t as in the module docstring.

    fast: draw all noise before the scan (the same draws) and use the model's fused `imagine_step`. Equal to the
    reference path (fast=False, which calls objective.step_cost) up to floating-point reassociation.
    Returns ℓ [n_mc, T]; full=True also returns (xs [n_mc, T+1, d_x], us [n_mc, T, d_u], ys [n_mc, T, d_y])."""
    if fast:
        return _rollout_fused(model, params, task, q_u, x0, key, u_max, n_mc, terms, x0_var, full)
    T, d_u = q_u["mu"].shape
    kx, kth, ks = jax.random.split(key, 3)
    X0 = jnp.broadcast_to(x0, (n_mc, x0.shape[0]))
    if x0_var is not None:
        X0 = X0 + jnp.sqrt(x0_var) * jax.random.normal(kx, X0.shape)
    thetas = jax.vmap(lambda k: model.sample_theta(params, k))(jax.random.split(kth, n_mc))
    sig = sigma(q_u)

    def body(X, inp):
        mu, K, xbar, s, k = inp
        ku, kd, ko = jax.random.split(k, 3)
        xbar = jax.lax.stop_gradient(xbar)
        U = u_max * jnp.tanh(mu + (X - xbar) @ K.T + s * jax.random.normal(ku, (n_mc, d_u)))
        Xn = jax.vmap(lambda th, x, u, kk: model.dyn_sample(params, th, x, u, kk))(
            thetas, X, U, jax.random.split(kd, n_mc))
        Y = jax.vmap(lambda th, x, kk: model.obs_sample(params, th, x, kk))(thetas, Xn, jax.random.split(ko, n_mc))
        l = jax.vmap(lambda xp, u, x, y: step_cost(model, params, task, xp, u, x, y, terms))(X, U, Xn, Y)
        return Xn, ((l, Xn, U, Y) if full else l)

    _, out = jax.lax.scan(body, X0, (q_u["mu"], q_u["K"], q_u["xbar"], sig, jax.random.split(ks, T)))
    return _collect(out, X0, full)


def _rollout_fused(model, params, task, q_u, x0, key, u_max, n_mc, terms, x0_var, full):
    T, d_u = q_u["mu"].shape
    check_terms(terms)
    kx, kth, ks = jax.random.split(key, 3)
    X0 = jnp.broadcast_to(x0, (n_mc, x0.shape[0]))
    if x0_var is not None:
        X0 = X0 + jnp.sqrt(x0_var) * jax.random.normal(kx, X0.shape)
    thetas = jax.vmap(lambda k: model.sample_theta(params, k))(jax.random.split(kth, n_mc))
    sig = sigma(q_u)
    cache = model.plan_cache(params)

    def draws(k):   # per time step, exactly the draws of the reference scan body
        ku, kd, ko = jax.random.split(k, 3)
        return (jax.random.normal(ku, (n_mc, d_u)),
                jax.vmap(model.dyn_noise)(jax.random.split(kd, n_mc)),
                jax.vmap(model.obs_noise)(jax.random.split(ko, n_mc)))

    EU, EX, EY = jax.vmap(draws)(jax.random.split(ks, T))

    def body(X, inp):
        mu, K, xbar, s, eu, ex, ey = inp
        xbar = jax.lax.stop_gradient(xbar)
        U = u_max * jnp.tanh(mu + (X - xbar) @ K.T + s * eu)
        Xn, Y, tm = jax.vmap(lambda th, x, u, a, b: model.imagine_step(params, cache, th, x, u, a, b))(
            thetas, X, U, ex, ey)
        l = combine({**tm, "pref": -jax.vmap(task.log_pref)(Y)}, terms)     # same order as objective.step_cost
        return Xn, ((l, Xn, U, Y) if full else l)

    _, out = jax.lax.scan(body, X0, (q_u["mu"], q_u["K"], q_u["xbar"], sig, EU, EX, EY))
    return _collect(out, X0, full)


def _collect(out, X0, full):
    if not full:
        return out.T
    l, xs, us, ys = out
    sw = lambda a: jnp.swapaxes(a, 0, 1)
    return l.T, (jnp.concatenate([X0[:, None], sw(xs)], 1), sw(us), sw(ys))


def free_energy(model, params, task, q_u, x0, key, u_max, n_mc=16, terms=ALL_TERMS, x0_var=None, fast=True):
    """Monte Carlo estimate of F_EFE on the horizon (module docstring), including the constant prior term."""
    T, d_u = q_u["mu"].shape
    ls = rollout(model, params, task, q_u, x0, key, u_max, n_mc, terms, x0_var, fast=fast)
    return ls.sum(1).mean() + T * d_u * jnp.log(2 * u_max)


def plan(model, params, task, q_u, x0, key, steps, u_max, n_mc=16, lr=0.05, clip=10.0,
         terms=ALL_TERMS, x0_var=None, fast=True, n_starts=2, n_select=128):
    """`steps` Adam steps on F_EFE with respect to q_u, with fresh simulated trajectories at every step.
    Returns (q_u, F per step [steps]).

    n_starts ≥ 2: candidate 0 is the given q_u (the warm start) and candidates 1, ..., n_starts − 1 are the initial
    factor `init_q`. Each candidate gets `steps` Adam steps (candidate j with key fold_in(key, j), candidate 0 with
    the key itself). Then F_EFE of every candidate is estimated from n_select trajectories on common random numbers
    and the candidate with the lowest estimate is returned. Far from the preferred observations only the epistemic
    terms act, and a warm-started plan that has settled on the boundary of the action box tends to stay there; the
    fresh candidate lets the planner leave it."""
    terms = tuple(terms)
    if n_starts > 1:
        T, d_u = q_u["mu"].shape
        fresh = init_q(T, d_u, q_u["K"].shape[2])
        fresh = {k: fresh[k].astype(q_u[k].dtype) for k in q_u}
        Q = jax.tree.map(lambda a, b: jnp.concatenate([a[None], jnp.broadcast_to(b, (n_starts - 1,) + b.shape)]),
                         q_u, fresh)
        keys = jnp.stack([key] + [jax.random.fold_in(key, j) for j in range(1, n_starts)])
        one = lambda q, k: plan(model, params, task, q, x0, k, steps, u_max, n_mc, lr, clip, terms, x0_var, fast,
                                n_starts=1)
        Qs, Fs = jax.vmap(one)(Q, keys)
        k_sel = jax.random.fold_in(key, 2**20 + 1)
        F_sel = jax.vmap(lambda q: free_energy(model, params, task, q, x0, k_sel, u_max, n_select, terms,
                                               x0_var, fast=fast))(Qs)
        i = jnp.argmin(F_sel)
        return jax.tree.map(lambda a: a[i], Qs), Fs[i]

    opt = optax.chain(optax.clip_by_global_norm(clip), optax.adam(lr))
    q_u = recentre(q_u, q_u["xbar"].at[0].set(x0))     # warm start: the old policy at the new belief mean

    def f(qp, xbar, k):
        q = {**qp, "xbar": xbar}
        T_, d_u = q["mu"].shape
        ls, (xs, _, _) = rollout(model, params, task, q, x0, k, u_max, n_mc, terms, x0_var, full=True, fast=fast)
        return ls.sum(1).mean() + T_ * d_u * jnp.log(2 * u_max), xs[:, :-1].mean(0)

    def step(c, k):
        qp, xbar, os = c
        (F, xm), g = jax.value_and_grad(f, has_aux=True)(qp, xbar, k)
        upd, os = opt.update(g, os, qp)
        qp = optax.apply_updates(qp, upd)
        q = recentre({**qp, "xbar": xbar}, jax.lax.stop_gradient(xm.at[0].set(x0)))
        return ({k_: q[k_] for k_ in qp}, q["xbar"], os), F

    qp = {k: v for k, v in q_u.items() if k != "xbar"}
    (qp, xbar, _), Fs = jax.lax.scan(step, (qp, q_u["xbar"], opt.init(qp)), jax.random.split(key, steps))
    return {**qp, "xbar": xbar}, Fs

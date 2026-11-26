"""How far the per-step plan is from convergence (paper, Sec. 6).

    python -m gradefe.experiments convergence measure PROBLEM SEED [every=6] [kmax=100]
    python -m gradefe.experiments convergence report      # results/paper/convergence.json

measure: for the checkpoints after episodes 1, 3 and 10 (`run agent PROBLEM all SEED ckpt=1,3,10`), the saved episode
is filtered again under the frozen networks, and the agent's own chain of plans is run along these beliefs, which
gives the warm start of every step. At every `every`-th step both candidates of imagine.plan (the warm start and the
fresh plan) are optimised for kmax Adam steps as in imagine.plan; the first 10 step keys equal those of the agent, so
iterate 10 is the agent's candidate. Per iterate the script records F_EFE on 128 common trajectories (the agent's
selection estimate) and, on a subset of iterates, on 512 common trajectories with their standard deviation.
report: per problem and phase, the decrease of F_EFE that iterates 10 to 100 still find (512 trajectories), the
standard deviation of one 16-trajectory estimate, how often the fresh plan wins the selection after 10 steps, and the
runs with K = 5 plan steps (`run agent PROBLEM all SEED K=5`).
"""
import glob
import os
import pickle
import time

import numpy as np

from . import runs as R
from .common import dump, kwargs, load, path, positional

EPS = (1, 3, 10)
PHASE = {1: "early", 3: "mid", 10: "late"}
K_DEF = 10
KS512 = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100)


def out_path(problem, seed, e):
    return path("convergence", f"{problem}_s{seed}_ep{e}.npz")


def measure(problem, seed, every=6, kmax=100):
    import jax
    import jax.numpy as jnp
    import optax
    import gradefe  # noqa: F401
    from gradefe.efe import imagine
    from gradefe.efe import perception as P

    m, cfg, A, env, task = R.build_agent(problem, "all")
    umax, terms = env.u_max, A.terms
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(cfg.lr_plan))
    ks512 = jnp.array(KS512)
    f = jnp.result_type(float)

    @jax.jit
    def filt(params, enc, y, u, key):
        k0, ks = jax.random.split(key)
        mu, v = P.enc0(enc, y[0])
        parts = mu + jnp.sqrt(v) * jax.random.normal(k0, (cfg.n_filter, m.d_x))

        def body(x, inp):
            uu, yy, k = inp
            xn = jax.vmap(lambda xx, kk: A._enc_sample(enc, xx, uu, yy, kk))(x, jax.random.split(k, cfg.n_filter))
            return xn, xn

        _, ps = jax.lax.scan(body, parts, (u, y[1:], jax.random.split(ks, u.shape[0])))
        return jnp.concatenate([parts[None], ps])

    q0 = jax.tree.map(lambda x: x.astype(f), imagine.init_q(cfg.T, m.d_u, m.d_x))

    @jax.jit
    def chain(params, parts_all, key):
        """The agent's chain of plans along the filtered beliefs: the warm start and plan key of every step."""
        k0, kc = jax.random.split(key)
        q, _ = A._plan(params, q0, parts_all[0], k0, cfg.K0, n_starts=1)

        def body(q, inp):
            parts, k = inp
            qn, _ = A._plan(params, q, parts, k, cfg.K)
            return imagine.shift(qn), (q, k)

        n = parts_all.shape[0] - 1
        _, (Qw, keys) = jax.lax.scan(body, imagine.shift(q), (parts_all[1:n], jax.random.split(kc, n - 1)))
        return Qw, keys        # index i <-> environment step i + 1

    def F_traj(params, q, mx, vx, key, n):
        ls = imagine.rollout(m, params, task, q, mx, key, umax, n, terms, vx)
        return ls.sum(1) + cfg.T * m.d_u * jnp.log(2 * umax)        # F per trajectory [n]

    def run_cand(params, q, mx, vx, key, ksel, k512):
        """imagine.plan (one candidate) for kmax steps, with diagnostics per iterate."""
        q = imagine.recentre(q, q["xbar"].at[0].set(mx))
        keys = jnp.concatenate([jax.random.split(key, K_DEF),
                                jax.random.split(jax.random.fold_in(key, 999), kmax - K_DEF)])

        def fF(qp, xbar, k):
            ls, (xs, _, _) = imagine.rollout(m, params, task, {**qp, "xbar": xbar}, mx, k, umax, cfg.n_mc, terms,
                                             vx, full=True)
            return ls.sum(1).mean() + cfg.T * m.d_u * jnp.log(2 * umax), xs[:, :-1].mean(0)

        def step(c, k):
            qp, xbar, os = c
            (F, xm), g = jax.value_and_grad(fF, has_aux=True)(qp, xbar, k)
            upd, os = opt.update(g, os, qp)
            qn = imagine.recentre({**optax.apply_updates(qp, upd), "xbar": xbar},
                                  jax.lax.stop_gradient(xm.at[0].set(mx)))
            return ({k_: qn[k_] for k_ in qp}, qn["xbar"], os), {**qp, "xbar": xbar}

        qp = {k: v for k, v in q.items() if k != "xbar"}
        (qp, xbar, _), Qs = jax.lax.scan(step, (qp, q["xbar"], opt.init(qp)), keys)
        Qall = jax.tree.map(lambda a, b: jnp.concatenate([a, b[None]]), Qs, {**qp, "xbar": xbar})   # 0..kmax
        F128 = jax.lax.map(lambda qq: F_traj(params, qq, mx, vx, ksel, cfg.n_select).mean(), Qall)
        L512 = jax.lax.map(lambda i: F_traj(params, jax.tree.map(lambda a: a[i], Qall), mx, vx, k512, 512), ks512)
        return dict(F128=F128, F512=L512.mean(1), sd512=L512.std(1))

    @jax.jit
    def per_state(params, qw, parts, key):
        mx, vx = A.belief(parts)
        fresh = jax.tree.map(lambda a: a.astype(qw["mu"].dtype), q0)
        ksel = jax.random.fold_in(key, 2**20 + 1)                    # the agent's selection key
        k512 = jax.random.fold_in(key, 31337)
        Q = jax.tree.map(lambda a, b: jnp.stack([a, b]), qw, fresh)
        keys = jnp.stack([key, jax.random.fold_in(key, 1)])        # as imagine.plan
        return jax.vmap(lambda q, k: run_cand(params, q, mx, vx, k, ksel, k512))(Q, keys)

    for e in EPS:
        t0 = time.time()
        with open(R.ckpt_path(problem, seed, e), "rb") as fh:
            c = pickle.load(fh)
        cast = lambda t: jax.tree.map(lambda a: jnp.asarray(a, f), t)   # noqa: E731
        params, enc = cast(c["params"]), cast(c["enc"])
        parts_all = filt(params, enc, jnp.asarray(c["y"], f), jnp.asarray(c["u"], f), jax.random.PRNGKey(31))
        Qw, keys = chain(params, parts_all, jax.random.PRNGKey(1000 + e))
        ts = np.arange(every, cfg.ep_len, every)
        res = [jax.device_get(per_state(params, jax.tree.map(lambda a: a[t - 1], Qw), parts_all[t], keys[t - 1]))
               for t in ts]
        np.savez(out_path(problem, seed, e), ts=ts, **{k: np.stack([r[k] for r in res]) for k in res[0]})
        print(f"{problem} s{seed} ep{e}: {len(ts)} states, {time.time() - t0:.0f}s", flush=True)


def report():
    out = {"plan": {}, "K5": {}}
    i10 = KS512.index(K_DEF)
    files = sorted(glob.glob(path("convergence", "*_s*_ep*.npz")))
    for prob in sorted({os.path.basename(f).rsplit("_s", 1)[0] for f in files}):
        for e in EPS:
            D = [np.load(f) for f in files if os.path.basename(f).startswith(f"{prob}_s") and f.endswith(f"_ep{e}.npz")]
            if not D:
                continue
            F512 = np.concatenate([d["F512"] for d in D])                 # [states, 2 candidates, len(KS512)]
            sd = np.concatenate([d["sd512"] for d in D])
            F128 = np.concatenate([d["F128"] for d in D])                 # [states, 2, kmax + 1]
            out["plan"][f"{prob}/{PHASE[e]}"] = dict(
                states=int(F512.shape[0]),
                remaining_decrease_after_10=float(np.median(F512[:, 0, i10] - F512[:, 0, -1])),
                sd_of_16_trajectory_estimate=float(np.median(sd[:, :, i10] / 4)),
                fresh_plan_wins_after_10=float(F128[:, :, K_DEF].argmin(1).mean()))
    for prob in ("pend_sparse", "mc_sparse"):
        rows = []
        for s in range(3):
            k5, k10 = (R.run_name("agent", prob, s, "all", K=k) + ".json" for k in (5, None))
            if os.path.exists(k5) and os.path.exists(k10):
                a, b = load(k5), load(k10)
                rows.append(dict(seed=s, success=a["success"],
                                 time_ratio=a["total_wall_s"] / b["total_wall_s"]))
        if rows:
            out["K5"][prob] = dict(successes=sum(r["success"] for r in rows), n=len(rows),
                                   mean_time_ratio=float(np.mean([r["time_ratio"] for r in rows])))
    dump(out, path("paper", "convergence.json"))
    print(out)


def main(cmd, args):
    if cmd == "measure":
        pos, kw = positional(args), kwargs(args)
        measure(pos[0], int(pos[1]), kw.get("every", 6), kw.get("kmax", 100))
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)

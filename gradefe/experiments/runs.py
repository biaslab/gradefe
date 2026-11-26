"""Runs: the F_EFE agent, the baselines and the random policy. One run = one method, problem and seed, from scratch.

    python -m gradefe.experiments run agent PROBLEM COND SEED [episodes=N] [K=K] [ckpt=1,3,10]
    python -m gradefe.experiments run pets PROBLEM SEED
    python -m gradefe.experiments run pets_bonus PROBLEM BETA SEED
    python -m gradefe.experiments run sac|mbpo PROBLEM SEED
    python -m gradefe.experiments jobs [all|main|scale|long|narrow|extra]   # the run commands of the paper

COND: all (the F_EFE agent), pref (preference-only agent) or b<β> (epistemic terms scaled by β, e.g. b0.3; the
preference-scale experiment). episodes defaults to 10; K overrides the number of plan steps per environment step
(the convergence check in the discussion); ckpt saves the agent's state after the listed episodes
(results/checkpoints/, used by the heatmaps and the convergence analysis).

Outputs: results/runs/<method>/<name>.json (record with one row per episode) and .npz (true states `s`, actions `u`;
for the agent also the plan diagnostics `terms`; for SAC and MBPO also the evaluation episodes `s_eval`, `u_eval`).
"""
import os
import pickle
import time

from gradefe import problems as PB

from .common import dump, kwargs, path, positional

EPISODES = 10
SEEDS = list(range(10))
BONUS_BETAS = (0.1, 1.0, 10.0)        # grid of bonus weights for PETS + bonus (0 = PETS)
GRID_SEEDS = list(range(6))           # seeds on which the best bonus weight is chosen
SCALE_BETAS = (0.1, 0.3, 3.0, 10.0)   # preference-scale runs (β = 0 and 1 are the pref and all runs)
SCALE_PROBLEMS = ("pend_sparse", "mc_sparse", "cp_sparse")
SCALE_SEEDS = list(range(6))
LONG_EPISODES = 100
EXTRA_SEEDS = list(range(10, 20))     # mountain car and acrobot, agent vs PETS + bonus (App. D)
NARROW_SEEDS = list(range(6))


def btag(b):
    return f"b{float(b):g}"


def run_name(method, problem, seed, cond=None, episodes=EPISODES, K=None):
    mid = f"_{cond}" if cond else ""
    tail = ("" if episodes == EPISODES else f"_e{episodes}") + ("" if K is None else f"_K{K}")
    return path("runs", method, f"{problem}{mid}_s{seed}{tail}")


# ---------------------------------------------------------------------------------------------- agent
def agent_terms(cond):
    from gradefe.efe import configs
    from gradefe.efe.objective import beta_terms
    return beta_terms(float(cond[1:])) if cond.startswith("b") else configs.TERMS[cond]


def build_agent(problem, cond, episodes=EPISODES, K=None):
    from gradefe.efe import configs
    env, task = PB.env_task(problem)
    m, cfg, A = configs.paper_agent(env, task, PB.ep_len(problem), agent_terms(cond),
                                    max_episodes=max(configs.CAPACITY_EPISODES, episodes))
    if K is not None:
        cfg = cfg._replace(K=K)
        A = type(A)(m, env, task, A.terms, cfg, enc_hidden=A.enc_hidden)
    return m, cfg, A, env, task


def ckpt_path(problem, seed, e):
    return path("checkpoints", f"{problem}_s{seed}_ep{e}.pkl")


def run_agent(problem, cond, seed, episodes=EPISODES, K=None, ckpt=()):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import gradefe  # noqa: F401  (precision, NPROC)
    from gradefe.efe import configs
    from gradefe.efe import perception as P

    m, cfg, A, env, task = build_agent(problem, cond, episodes, K)
    kind = PB.kind(problem)

    @jax.jit
    def rmse1(params, enc, y, u, key):
        """One-step prediction error of y under the filtered means, and of the persistence prediction y_t."""
        mx, _ = P.filter(m, params, enc, y, u, key, n=32)
        pred = jax.vmap(lambda x, uu: m.decode_mean(params, m.dyn_mean(params, x, uu)))(mx[:-1], u)
        return jnp.sqrt(((pred - y[1:]) ** 2).mean()), jnp.sqrt(((y[1:] - y[:-1]) ** 2).mean())

    lp = jax.jit(jax.vmap(task.log_pref))
    st = A.init(configs.init_key(seed))
    hist, S, U, TM = [], [], [], []
    t_start = time.time()
    for e in range(episodes):
        pre = (st["params"], st["enc"])
        t0 = time.time()
        st, ep, lg, ll = A.run_episode(st, configs.episode_key(seed, e))
        jax.block_until_ready(st["params"])
        s, u, F, tm = (np.asarray(lg[k]) for k in ("s", "u", "F", "terms"))
        kr = jax.random.PRNGKey(99)
        r_pre, r_pers = rmse1(*pre, ep["y"], ep["u"], kr)
        r_post, _ = rmse1(st["params"], st["enc"], ep["y"], ep["u"], kr)
        finite = all(bool(np.all(np.isfinite(np.asarray(v)))) for v in jax.tree.leaves((st["params"], st["enc"])))
        row = dict(episode=e, wall_s=time.time() - t0, **PB.success_row(kind, s),
                   plan_neglogpref=float(np.nanmean(tm[:, 0])), plan_dyn_ig=float(np.nanmean(tm[:, 1])),
                   plan_obs_nov=float(np.nanmean(tm[:, 2])), real_neglogpref=float(-np.asarray(lp(ep["y"][1:])).mean()),
                   ig_exec=float(np.nanmean(np.asarray(lg["ig_exec"]))), F_last_mean=float(np.nanmean(F)),
                   rmse1_pre=float(r_pre), rmse1_post=float(r_post), rmse1_persistence=float(r_pers),
                   loss_last=[float(l["loss_last"]) for l in ll],
                   frac_u_sat=float((np.abs(u) > 0.99 * env.u_max).mean()),
                   nan_ok=bool(finite and np.isfinite(s).all() and np.isfinite(u).all() and np.isfinite(F).all()))
        hist.append(row)
        S.append(s), U.append(u), TM.append(tm)
        print(f"{problem} {cond} s{seed} ep{e} {row['wall_s']:.0f}s frac {row['success_frac']:.2f} "
              f"prim {row['primary']:.2f} ig {row['plan_dyn_ig']:.4f} nan_ok {row['nan_ok']}", flush=True)
        if e + 1 in ckpt:
            with open(ckpt_path(problem, seed, e + 1), "wb") as f:
                pickle.dump(dict(problem=problem, seed=seed, episode=e + 1, params=jax.device_get(st["params"]),
                                 enc=jax.device_get(st["enc"]), s=s, y=np.asarray(ep["y"]), u=np.asarray(ep["u"])), f)
    out = dict(method="agent", problem=problem, cond=cond, terms=list(A.terms), seed=seed, episodes=episodes,
               ep_len=cfg.ep_len, cfg=cfg._asdict(), model=configs.PAPER_MODEL,
               x64=bool(jax.config.jax_enable_x64), success=PB.success_of(kind, hist), history=hist,
               total_wall_s=time.time() - t_start)
    base = run_name("agent", problem, seed, cond, episodes, K)
    dump(out, base + ".json")
    np.savez_compressed(base + ".npz", s=np.stack(S), u=np.stack(U), terms=np.stack(TM))
    return out


# ------------------------------------------------------------------------------------------- baselines
def run_baseline(method, problem, seed, beta=0.0, episodes=EPISODES):
    import jax
    import numpy as np
    import gradefe  # noqa: F401  (precision, NPROC)
    from gradefe.baselines.common import get_problem

    prob = get_problem(problem)
    ev = None
    if method in ("pets", "pets_bonus"):
        from gradefe.baselines.pets import PETS, Config
        cfg = Config()
        algo = PETS(prob, cfg, max_episodes=episodes, beta=beta, bonus_n=1 if beta else None)
    elif method == "sac":
        from gradefe.baselines.sac import SACRunner, Config
        cfg, algo = Config(), SACRunner(prob, max_episodes=episodes)
    elif method == "mbpo":
        from gradefe.baselines.mbpo import MBPO, Config
        cfg, algo = Config(), MBPO(prob, max_episodes=episodes)
    else:
        raise SystemExit(__doc__)
    if method in ("sac", "mbpo"):
        from gradefe.baselines.greedy import GreedyEval
        ev = GreedyEval(algo, prob, seed, method)
    tag = f"{problem} s{seed}" + (f" {btag(beta)}" if beta else "")
    log = (lambda s: ev.log(f"{tag} {s}")) if ev else (lambda s: print(f"{tag} {s}", flush=True))
    t0 = time.time()
    hist, traj = algo.run(seed, episodes, log=log)
    if ev:      # score SAC and MBPO on the evaluation episode after each training episode
        hist = [dict(ev.rows[e]["row"], episode=e, wall_s=h["wall_s"], train=h) for e, h in enumerate(hist)]
    out = dict(method=method, problem=problem, seed=seed, beta=float(beta), episodes=episodes, ep_len=prob.ep_len,
               cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg._asdict().items()},
               x64=bool(jax.config.jax_enable_x64), history=hist, total_wall_s=time.time() - t0)
    base = run_name(method, problem, seed, btag(beta) if method == "pets_bonus" else None, episodes)
    dump(out, base + ".json")
    arrays = dict(s=np.stack([t[0] for t in traj]), u=np.stack([t[1] for t in traj]))
    if ev:
        arrays.update(s_eval=np.stack([r["s"] for r in ev.rows]), u_eval=np.stack([r["u"] for r in ev.rows]))
    np.savez_compressed(base + ".npz", **arrays)
    return out


# ------------------------------------------------------------------------------------------ random policy
def random_policies(env, n, ep_len, key):
    """True-state trajectories [n, ep_len, d_s] from env.reset under four action sequences: zero, iid uniform,
    uniform held for 10 steps, and bang-bang (±u_max) held for 10 steps. The paper's random reference is the last."""
    import jax
    import jax.numpy as jnp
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

    ka, kb, _ = jax.random.split(key, 3)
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


def random_reference(problem, n=1000):
    """Success rows of n episodes of the held bang-bang random policy (key PRNGKey(0))."""
    import jax
    import numpy as np
    env, _ = PB.env_task(problem)
    S = np.asarray(random_policies(env, n, PB.ep_len(problem), jax.random.PRNGKey(0))["held10_bangbang"])
    return [PB.success_row(PB.kind(problem), s) for s in S]


# -------------------------------------------------------------------------------------------------- jobs
PY = "python -m gradefe.experiments run"


def job_lines(which="all"):
    """Run commands of the paper. The PETS + bonus runs at the chosen weight need the grid runs first (the weight is
    chosen on seeds 0-5); until then those lines are omitted with a note."""
    from .analysis import best_bonus_beta
    J = []
    if which in ("all", "main"):
        for p in PB.SPARSE + PB.DENSE:
            for s in SEEDS:
                J += [f"{PY} {m} {p} {s}" for m in ("pets", "sac", "mbpo")]
                J += [f"{PY} agent {p} {c} {s}" for c in ("all", "pref")]
            if p in PB.SPARSE:
                J += [f"{PY} pets_bonus {p} {b:g} {s}" for b in BONUS_BETAS for s in GRID_SEEDS]
                bb = best_bonus_beta(p)
                if bb is None:
                    J.append(f"# {p}: run the grid first; the best bonus weight is chosen on seeds 0-5")
                elif bb > 0:
                    J += [f"{PY} pets_bonus {p} {bb:g} {s}" for s in SEEDS if s not in GRID_SEEDS]
    if which in ("all", "scale"):
        J += [f"{PY} agent {p} {btag(b)} {s}" for p in SCALE_PROBLEMS for b in SCALE_BETAS for s in SCALE_SEEDS]
    if which in ("all", "long"):
        J += [f"{PY} agent {p} all {s} episodes={LONG_EPISODES}" for p in PB.SPARSE for s in SEEDS]
    if which in ("all", "extra"):
        for p in ("mc_sparse", "acrobot"):
            bb = best_bonus_beta(p)
            J += [f"{PY} agent {p} all {s}" for s in EXTRA_SEEDS]
            if bb:
                J += [f"{PY} pets_bonus {p} {bb:g} {s}" for s in EXTRA_SEEDS]
    if which in ("all", "narrow"):
        J += [f"{PY} {m} cp_narrow {s}" for m in ("sac", "mbpo") for s in NARROW_SEEDS]
        J += [f"{PY} agent cp_narrow {c} {s}" for c in ("all", "pref") for s in NARROW_SEEDS]
    if which in ("all", "extra"):
        J += [f"{PY} agent {p} all {s} ckpt=1,3,10" for p in ("pend_sparse", "mc_sparse") for s in (0, 1)]
        J += [f"{PY} agent {p} all {s} K=5" for p in ("pend_sparse", "mc_sparse") for s in (0, 1, 2)]
    return [j for j in J if j.startswith("#") or not _done(j)]


def _done(line):
    a = line.split()[4:]
    method, rest = a[0], a[1:]
    kw = kwargs(rest)
    pos = positional(rest)
    if method == "agent" and "ckpt" in kw:
        return all(os.path.exists(ckpt_path(pos[0], int(pos[2]), int(e))) for e in str(kw["ckpt"]).split(","))
    if method == "agent":
        base = run_name("agent", pos[0], int(pos[2]), pos[1], kw.get("episodes", EPISODES), kw.get("K"))
    elif method == "pets_bonus":
        base = run_name(method, pos[0], int(pos[2]), btag(float(pos[1])))
    else:
        base = run_name(method, pos[0], int(pos[1]))
    return os.path.exists(base + ".json")


def main(cmd, args):
    if cmd == "jobs":
        print("\n".join(job_lines(args[0] if args else "all")))
        return
    pos, kw = positional(args), kwargs(args)
    if cmd == "agent":
        ckpt = tuple(int(e) for e in str(kw.get("ckpt", "")).split(",") if e)
        run_agent(pos[0], pos[1], int(pos[2]), episodes=kw.get("episodes", EPISODES), K=kw.get("K"), ckpt=ckpt)
    elif cmd == "pets_bonus":
        run_baseline(cmd, pos[0], int(pos[2]), beta=float(pos[1]))
    elif cmd in ("pets", "sac", "mbpo"):
        run_baseline(cmd, pos[0], int(pos[1]))
    else:
        raise SystemExit(__doc__)

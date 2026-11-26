"""Every number and table of the paper, computed from the runs.

    python -m gradefe.experiments analysis      # results/paper/summary.json, results/paper/tables.tex

Metric: the fraction of the steps of an episode in the goal region (`success_frac`), in the tenth episode. SAC and MBPO
are scored on their evaluation episode after training episode 10 (baselines.greedy); the other methods on their
tenth training episode. PETS + bonus uses the weight chosen on seeds 0-5 (`best_bonus_beta`).
"""
import json
import os

import numpy as np

from gradefe import problems as PB

from . import runs as R
from .common import dump, load, path

E10 = R.EPISODES - 1
BASELINES = ("pref", "pets", "pets_bonus", "mbpo", "sac")       # columns of the main table besides the agent
NAMES = {"agent": "Ours", "pref": "Pref. only", "pets": "PETS", "pets_bonus": "PETS + bonus", "mbpo": "MBPO",
         "sac": "SAC"}
COVER = {  # state-space grid for the coverage numbers: (state dims, ranges, bins per dim)
    "pend_sparse": ((0, 1), [(-np.pi, np.pi), (-8.0, 8.0)], 30),
    "acrobot": ((0, 1, 2, 3), [(-np.pi, np.pi), (-np.pi, np.pi), (-4 * np.pi, 4 * np.pi), (-9 * np.pi, 9 * np.pi)], 10),
}


# ------------------------------------------------------------------------------------------ loading
def _record(method, problem, seed, cond=None, episodes=R.EPISODES):
    p = R.run_name(method, problem, seed, cond, episodes) + ".json"
    return load(p) if os.path.exists(p) else None


def best_bonus_beta(problem):
    """Weight of PETS + bonus on `problem`, chosen on seeds 0-5 among {0} ∪ BONUS_BETAS: most successes in episode
    10, then the higher mean success statistic, then the smaller weight. None until every grid run exists."""
    rows = []
    for b in (0.0,) + R.BONUS_BETAS:
        hs = []
        for s in R.GRID_SEEDS:
            r = _record("pets", problem, s) if b == 0 else _record("pets_bonus", problem, s, R.btag(b))
            if r is None:
                return None
            hs.append(r["history"][E10])
        ok = sum(h["primary"] >= PB.success_threshold(PB.kind(problem)) for h in hs)
        rows.append((ok, float(np.mean([h["primary"] for h in hs])), -b, b))
    return max(rows)[3]


def cell(method, problem, seeds=R.SEEDS, cond=None, episodes=R.EPISODES):
    """Records of one table cell; method in agent | pref | pets | pets_bonus | mbpo | sac."""
    if method == "pref":
        method, cond = "agent", "pref"
    elif method == "agent" and cond is None:
        cond = "all"
    if method == "pets_bonus":
        b = best_bonus_beta(problem)
        if b is None:
            return []
        method, cond = ("pets", None) if b == 0 else ("pets_bonus", R.btag(b))
    out = [_record(method, problem, s, cond, episodes) for s in seeds]
    return [r for r in out if r is not None]


def frac(r, e=E10):
    return r["history"][e]["success_frac"]


def ok(r, problem, e=E10, train=False):
    h = r["history"][e]
    h = h.get("train", h) if train else h
    return bool(h["primary"] >= PB.success_threshold(PB.kind(problem)))


# ------------------------------------------------------------------------------------------ statistics
def superiority(a, b):
    """P(a randomly chosen value of a > one of b), ties counted 1/2."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def mwu(a, b):
    from scipy.stats import mannwhitneyu
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def fisher(k1, n1, k2, n2):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run_max
    return adj


def coverage(S, problem):
    """Fraction of grid cells visited up to each episode. S [E, T, d_s] true states."""
    dims, rng, nb = COVER[problem]
    idx = [np.clip(((S[..., d] - lo) / (hi - lo) * nb).astype(int), 0, nb - 1) for d, (lo, hi) in zip(dims, rng)]
    flat = np.ravel_multi_index(idx, [nb] * len(dims))
    seen, cum = set(), []
    for e in range(S.shape[0]):
        seen |= set(np.unique(flat[e]).tolist())
        cum.append(len(seen) / nb ** len(dims))
    return np.array(cum)


def _npz(method, problem, seed, cond=None):
    return np.load(R.run_name(method, problem, seed, cond) + ".npz")


# ------------------------------------------------------------------------------------------ sections
def main_table():
    """Table 1, the probabilities of superiority and the Mann-Whitney tests (paper Sec. 5, App. D)."""
    out = {"beta_star": {}, "cells": {}, "superiority": {}, "mwu": {}, "random": {}}
    for p in PB.SPARSE:
        out["beta_star"][p] = best_bonus_beta(p)
        rows = R.random_reference(p)
        out["random"][p] = dict(frac=float(np.mean([r["success_frac"] for r in rows])),
                                reach=float(np.mean([r["success_frac"] > 0 for r in rows])))
        vals = {m: [frac(r) for r in cell(m, p)] for m in ("agent",) + BASELINES}
        for m, v in vals.items():
            out["cells"][f"{p}/{m}"] = dict(n=len(v), mean=float(np.mean(v)) if v else None,
                                             sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)
        for m in BASELINES:
            if vals["agent"] and vals[m]:
                out["superiority"][f"{p}/agent>{m}"] = superiority(vals["agent"], vals[m])
                out["mwu"][f"{p}/agent-{m}"] = mwu(vals["agent"], vals[m])
    # one family of tests for "better than every baseline" on pendulum, acrobot and cart-pole
    fam = [k for k in out["mwu"] if k.split("/")[0] in ("pend_sparse", "acrobot", "cp_sparse")
           and not k.endswith("-pref") and not (k.startswith("cp_sparse") and k.endswith("pets_bonus")
                                                 and out["beta_star"]["cp_sparse"] == 0)]
    out["mwu_holm"] = dict(zip(fam, holm([out["mwu"][k] for k in fam])))
    return out


def success_counts():
    """App. D, success table: successes in episode 10 under the success tests, with Fisher exact tests."""
    out = {"counts": {}, "fisher": {}}
    for p in PB.SPARSE + PB.DENSE:
        for m in ("agent",) + BASELINES:
            if m == "pets_bonus" and p in PB.DENSE:
                continue
            rs = cell(m, p)
            out["counts"][f"{p}/{m}"] = [sum(ok(r, p, train=p in PB.DENSE) for r in rs), len(rs)]
    for p in PB.SPARSE:
        a = out["counts"][f"{p}/agent"]
        best = max(("pets", "mbpo", "sac"), key=lambda m: out["counts"][f"{p}/{m}"][0])
        b = out["counts"][f"{p}/{best}"]
        out["fisher"][f"{p}/agent-best_of_pets_mbpo_sac"] = dict(best=best, p=fisher(*a, *b))
    for p in PB.DENSE:
        a, b = out["counts"][f"{p}/agent"], out["counts"][f"{p}/pets"]
        out["fisher"][f"{p}/agent-pets"] = fisher(*a, *b)
    # agent vs PETS + bonus: seeds 0-19 on the mountain car and the acrobot, 0-9 on the others; Holm over the four
    ps = {}
    for p in PB.SPARSE:
        seeds = R.SEEDS + (R.EXTRA_SEEDS if p in ("mc_sparse", "acrobot") else [])
        a, b = cell("agent", p, seeds), cell("pets_bonus", p, seeds)
        ka, kb = sum(ok(r, p) for r in a), sum(ok(r, p) for r in b)
        ps[p] = fisher(ka, len(a), kb, len(b))
        out["fisher"][f"{p}/agent-pets_bonus"] = dict(agent=[ka, len(a)], bonus=[kb, len(b)], p=ps[p])
    for p, a in zip(ps, holm(list(ps.values()))):
        out["fisher"][f"{p}/agent-pets_bonus"]["p_holm"] = a
    return out


def learning_curves():
    """Sec. 5: interactions to more than half of the steps upright, and the best baseline within ten episodes."""
    out = {"half": {}, "max_baseline": None, "above_random_from_episode": {}}
    best = 0.0
    for p in PB.SPARSE:
        H = PB.ep_len(p)
        m = np.mean([[h["success_frac"] for h in r["history"][:R.EPISODES]] for r in cell("agent", p)], 0)
        above = np.nonzero(m > 0.5)[0]
        out["half"][p] = int((above[0] + 1) * H) if len(above) else None
        rnd = np.mean([r["success_frac"] for r in R.random_reference(p)])
        below = np.nonzero(m <= rnd)[0]
        out["above_random_from_episode"][p] = int(below[-1] + 2) if len(below) else 1
        for b in ("pets", "pets_bonus", "mbpo", "sac"):
            rs = cell(b, p)
            if rs:
                best = max(best, float(np.mean([[h["success_frac"] for h in r["history"][:R.EPISODES]]
                                                for r in rs], 0).max()))
    out["max_baseline"] = best
    return out


def exploration():
    """Sec. 5: state-space coverage by episode 10 (agent and preference-only agent) and the planned terms in the
    tenth episode on the pendulum (seed 0)."""
    out = {"coverage": {}}
    for p in COVER:
        for c in ("all", "pref"):
            C = [coverage(_npz("agent", p, s, c)["s"], p)[E10] for s in R.SEEDS
                 if os.path.exists(R.run_name("agent", p, s, c) + ".npz")]
            out["coverage"][f"{p}/{c}"] = float(np.mean(C)) if C else None
    tm = _npz("agent", "pend_sparse", 0, "all")["terms"][E10]          # [ep_len, 4]
    out["pend_ep10_epistemic_per_step"] = float(np.mean(tm[:, 1] + tm[:, 2]))
    out["pend_ep10_neglogpref_first"] = float(tm[0, 0])
    small = np.nonzero(tm[:, 0] < 0.1)[0]
    out["pend_ep10_neglogpref_below_0.1_at_step"] = int(small[0] + 1) if len(small) else None
    return out


def preference_scale():
    """App. E: the agent with the epistemic terms scaled by β (= preference temperature τ)."""
    out = {}
    for p in R.SCALE_PROBLEMS:
        for b in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
            cond = "pref" if b == 0 else ("all" if b == 1 else R.btag(b))
            rs = [r for r in (_record("agent", p, s, cond) for s in R.SCALE_SEEDS) if r is not None]
            v = [frac(r) for r in rs]
            out[f"{p}/{b:g}"] = dict(n=len(rs), mean=float(np.mean(v)) if v else None,
                                     sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                     successes=sum(ok(r, p) for r in rs))
    return out


def long_runs():
    """Sec. 5: runs of 100 episodes; mean fraction in episodes 91-100 and in episode 10."""
    out = {}
    for p in PB.SPARSE:
        rs = cell("agent", p, episodes=R.LONG_EPISODES)
        if rs:
            out[p] = dict(n=len(rs), last10=float(np.mean([[frac(r, e) for e in range(90, 100)] for r in rs])),
                          ep10=float(np.mean([frac(r) for r in rs])))
    return out


def mountain_car():
    """App. D, mountain car: first reach of the goal, second-episode fraction, preference-only agent, random policy."""
    rs = cell("agent", "mc_sparse")
    pr = cell("pref", "mc_sparse")
    H = PB.ep_len("mc_sparse")
    first = []                     # (episode, environment steps from the start of the run) of the first goal step
    for r in rs:
        e = next((i for i, h in enumerate(r["history"]) if h["first_success_step"] is not None), None)
        if e is not None:
            first.append((e, e * H + r["history"][e]["first_success_step"]))
    return dict(reach_in_first_episode=sum(e == 0 for e, _ in first), n=len(rs),
                median_steps_to_first_reach=float(np.median([t for _, t in first])) if first else None,
                frac_ep2=float(np.mean([frac(r, 1) for r in rs])) if rs else None,
                pref_reach_by_episode=[sum(r["history"][e]["primary"] >= 1 for r in pr) for e in range(R.EPISODES)],
                random_reach=float(np.mean([r["primary"] for r in R.random_reference("mc_sparse")])),
                random_frac=float(np.mean([r["success_frac"] for r in R.random_reference("mc_sparse")])))


def narrow_cartpole():
    """Discussion: the cart-pole with the narrow preference. Successes in episode 10 and steps at the track limit."""
    out = {}
    for m in ("agent", "pref", "mbpo", "sac"):
        rs = cell(m, "cp_narrow", R.NARROW_SEEDS)
        out[m] = [sum(ok(r, "cp_narrow") for r in rs), len(rs)]
    rs = cell("agent", "cp_narrow", R.NARROW_SEEDS)
    if rs:
        out["agent_frac_steps_at_wall"] = float(np.mean([h["frac_at_wall"] for r in rs for h in r["history"]]))
    return out


# ------------------------------------------------------------------------------------------ tables
def _pm(c):
    return "--" if c["mean"] is None else f"{c['mean']:.2f} $\\pm$ {c['sd']:.2f}"


def tables(S):
    lines = ["% Table 1: fraction of steps in the goal region in the tenth episode, mean ± sd over seeds",
             " & ".join(["Problem", "$H$"] + [NAMES[m] for m in ("agent",) + BASELINES] + ["Random"]) + r" \\"]
    for p in PB.SPARSE:
        cs = [_pm(S["main"]["cells"][f"{p}/{m}"]) for m in ("agent",) + BASELINES]
        lines.append(" & ".join([p, str(PB.ep_len(p))] + cs + [f"{S['main']['random'][p]['frac']:.2f}"]) + r" \\")
    lines += ["", "% App. D: successes in episode 10"]
    for p in PB.SPARSE + PB.DENSE:
        cs = [S["counts"]["counts"].get(f"{p}/{m}") for m in ("agent",) + BASELINES]
        lines.append(" & ".join([p] + ["--" if c is None else f"{c[0]}/{c[1]}" for c in cs]) + r" \\")
    lines += ["", "% App. E: preference scale, mean ± sd and successes over 6 seeds"]
    for p in R.SCALE_PROBLEMS:
        cs = [S["scale"][f"{p}/{b:g}"] for b in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)]
        lines.append(" & ".join([p] + [_pm(c) for c in cs]) + r" \\")
        lines.append(" & ".join([""] + [f"{c['successes']}/{c['n']}" for c in cs]) + r" \\")
    return "\n".join(lines) + "\n"


def main(cmd="", args=()):
    S = dict(main=main_table(), counts=success_counts(), curves=learning_curves(), exploration=exploration(),
             scale=preference_scale(), long=long_runs(), mountain_car=mountain_car(), narrow=narrow_cartpole())
    dump(S, path("paper", "summary.json"))
    with open(path("paper", "tables.tex"), "w") as f:
        f.write(tables(S))
    print(json.dumps(S, indent=1))

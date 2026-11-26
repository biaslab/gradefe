"""Information gain about the transition weights over the state space of the pendulum (paper, Fig. 3).

    python -m gradefe.experiments heatmaps        # results/paper/figures/heatmaps/, results/paper/heatmaps.json

Inputs: the checkpoints of `run agent pend_sparse all 0 ckpt=1,3,10` (the agent's state after episodes 1, 3 and 10)
and the true states of the same run (results/runs/agent/pend_sparse_all_s0.npz).

For every state s on a 121 × 121 grid over (θ, ω): y(s) is the noise-free observation, x(s) = m_0(y(s)) the mean of the
filter's q(x_0 | y_0), and the map shows max_u I(x'; θ_dyn | x(s), u) over 41 actions in [−u_max, u_max]. White dots:
the true states visited up to the checkpoint. heatmaps.json holds the median of the map over the grid cells the agent
has and has not visited.
"""
import pickle

import numpy as np

from . import runs as R
from .common import dump, path

PROBLEM, SEED, EPS = "pend_sparse", 0, (1, 3, 10)
NG, NU = 121, 41
RANGE = ((-np.pi, np.pi), (-8.0, 8.0))
LABELS = (r"angle $\theta$ (rad)", r"$\omega$ (rad/s)")


def compute():
    import jax
    import jax.numpy as jnp
    import gradefe  # noqa: F401
    from gradefe import problems as PB
    from gradefe.efe import configs, envs
    from gradefe.efe import perception as P

    env, task = PB.env_task(PROBLEM)
    env0 = envs.pendulum(sigma_y=0.0)                                # noise-free observation map
    m, cfg, A = configs.paper_agent(env, task, PB.ep_len(PROBLEM))
    g0, g1 = np.linspace(*RANGE[0], NG), np.linspace(*RANGE[1], NG)
    G0, G1 = np.meshgrid(g0, g1)                                     # [NG (ω), NG (θ)]
    f = jnp.result_type(float)
    S = jnp.asarray(np.stack([G0.ravel(), G1.ravel()], 1), f)
    Y = jax.vmap(lambda s: env0.observe(s, jax.random.PRNGKey(0)))(S)
    Ug = jnp.linspace(-env.u_max, env.u_max, NU)[:, None].astype(f)

    @jax.jit
    def dyn_map(params, enc):
        def one(y):
            x = P.enc0(enc, y)[0]
            return jax.vmap(lambda u: m.dyn_info_gain(params, x, u))(Ug).max()
        return jax.lax.map(one, Y, batch_size=1024)

    s_run = np.load(R.run_name("agent", PROBLEM, SEED, "all") + ".npz")["s"]       # [episodes, ep_len, 2]
    out = {"g0": g0, "g1": g1}
    for e in EPS:
        with open(R.ckpt_path(PROBLEM, SEED, e), "rb") as fh:
            c = pickle.load(fh)
        assert np.array_equal(c["s"], s_run[e - 1]), f"checkpoint {e} is not from the stored run"
        cast = lambda t: jax.tree.map(lambda a: jnp.asarray(a, f), t)   # noqa: E731
        out[f"ep{e}/dyn"] = np.asarray(dyn_map(cast(c["params"]), cast(c["enc"]))).reshape(NG, NG)
        out[f"ep{e}/visited"] = s_run[:e].reshape(-1, 2)
    return out


def medians(D):
    """Median of the map over the grid cells visited and not visited up to each checkpoint."""
    g0, g1, out = D["g0"], D["g1"], {}
    for e in EPS:
        v = D[f"ep{e}/visited"]
        h, _, _ = np.histogram2d(v[:, 1], v[:, 0], bins=[len(g1), len(g0)], range=[[g1[0], g1[-1]], [g0[0], g0[-1]]])
        M, vis = D[f"ep{e}/dyn"], h > 0
        out[f"ep{e}"] = dict(visited=float(np.median(M[vis])), unvisited=float(np.median(M[~vis])),
                             max=float(M.max()), frac_cells_visited=float(vis.mean()))
    return out


def figures(D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6})
    allv = np.concatenate([D[f"ep{e}/dyn"].ravel() for e in EPS])
    norm = LogNorm(max(float(np.percentile(allv, 1)), float(allv.max()) * 1e-4), float(allv.max()))

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(path("paper", "figures", "heatmaps", f"{name}.{ext}"), dpi=200)
        plt.close(fig)

    for e in EPS:
        fig, ax = plt.subplots(figsize=(2.4, 1.9), constrained_layout=True)
        ax.set_xlim(D["g0"][0], D["g0"][-1]), ax.set_ylim(D["g1"][0], D["g1"][-1])
        ax.set_autoscale_on(False)
        ax.pcolormesh(D["g0"], D["g1"], D[f"ep{e}/dyn"], norm=norm, cmap="viridis", shading="nearest",
                      rasterized=True)
        v = D[f"ep{e}/visited"]
        ax.scatter(v[:, 0], v[:, 1], s=1.2, c="white", alpha=0.45, lw=0, rasterized=True)
        ax.set_xlabel(LABELS[0]), ax.set_ylabel(LABELS[1])
        save(fig, f"pend_sparse_dyn_ep{e}")
    fig, ax = plt.subplots(figsize=(0.32, 1.9), constrained_layout=True)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=ax)
    cb.set_label(r"$\max_u I(x';\theta_{\mathrm{dyn}}\mid x,u)$ (nats)")
    save(fig, "pend_sparse_dyn_colorbar")


def main(cmd="", args=()):
    D = compute()
    figures(D)
    stats = medians(D)
    dump(stats, path("paper", "heatmaps.json"))
    print(stats)

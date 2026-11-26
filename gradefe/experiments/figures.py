"""Figures of the paper: the control problems, the mountain car and the learning curves.

    python -m gradefe.experiments figures [all|environments|mountain_car|curves]   # results/paper/figures/
"""
import numpy as np

from gradefe import problems as PB

from . import analysis as A
from . import runs as R
from .common import path

C_AGENT, C_GOAL, C_WALL = "#1f2a44", "#1baf7a", "0.6"
STYLE = {  # method -> line style of the learning curves
    "agent": dict(color="#2a78d6", ls="-", marker="o", label="Ours"),
    "pref": dict(color="#eb6834", ls="--", marker="s", label="Preference only"),
    "pets": dict(color="#1baf7a", ls="-.", marker="^", label="PETS"),
    "pets_bonus": dict(color="#7d4ccf", ls=(0, (3, 1, 1, 1)), marker="D", label="PETS + bonus"),
    "mbpo": dict(color="#eda100", ls=":", marker="D", label="MBPO"),
    "sac": dict(color="#e87ba4", ls=(0, (5, 1, 1, 1)), marker="v", label="SAC"),
}
TITLE = {"pend_sparse": "Pendulum", "mc_sparse": "Mountain car", "acrobot": "Acrobot", "cp_sparse": "Cart-pole"}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(path("paper", "figures", f"{name}.{ext}"), dpi=200)
    print("wrote", path("paper", "figures", f"{name}.pdf"))


# ------------------------------------------------------------------------------------------ environments
def _bare(ax):
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _goal_wedge(ax, c, r, tol):
    from matplotlib.patches import Wedge
    ax.add_patch(Wedge(c, r, 90 - np.degrees(tol), 90 + np.degrees(tol), color=C_GOAL, alpha=0.3, lw=0, zorder=1))


def draw_pendulum(ax):
    from matplotlib.patches import Circle
    th, L = 2.3, 1.0                       # pole length 1, θ = 0 upright; goal |θ| < 0.2
    _goal_wedge(ax, (0, 0), 1.25 * L, 0.2)
    tip = (L * np.sin(th), L * np.cos(th))
    ax.add_patch(Circle((0, 0), L, fill=False, ls=":", color=C_WALL, lw=0.6))
    ax.plot([0, tip[0]], [0, tip[1]], "-", color=C_AGENT, lw=2)
    ax.plot(*tip, "o", color=C_AGENT, ms=6)
    ax.plot(0, 0, "o", color="white", mec=C_AGENT, ms=4, zorder=5)
    ax.set_xlim(-1.4, 1.4), ax.set_ylim(-1.4, 1.4)


def draw_cartpole(ax):
    from matplotlib.patches import Rectangle
    xlim, half, x, th = 2.4, 0.5, -0.8, 1.3   # track |x| ≤ 2.4, pole length 2·0.5; goal |θ| < 0.2
    ax.plot([-xlim - 0.2, xlim + 0.2], [0, 0], "-", color=C_WALL, lw=1)
    for w in (-xlim, xlim):
        ax.plot([w, w], [-0.25, 0.35], "-", color=C_WALL, lw=2.5, solid_capstyle="butt")
    cw, ch = 0.5, 0.3                      # cart size: drawing only (the model has no cart extent)
    ax.add_patch(Rectangle((x - cw / 2, -ch / 2), cw, ch, color=C_AGENT, zorder=3))
    _goal_wedge(ax, (x, 0), 2.6 * half, 0.2)
    tip = (x + 2 * half * np.sin(th), 2 * half * np.cos(th))
    ax.plot([x, tip[0]], [0, tip[1]], "-", color=C_AGENT, lw=2, zorder=4)
    ax.plot(x, 0, "o", color="white", mec=C_AGENT, ms=3, zorder=5)
    ax.set_xlim(-2.8, 2.8), ax.set_ylim(-1.3, 1.5)


def draw_acrobot(ax):
    from matplotlib.patches import Circle
    th1, th2 = 1.6, 0.6                    # links of length 1, θ1 = 0 hanging; goal: tip height > 1
    ax.axhline(1.0, color=C_GOAL, lw=1.2, ls="--", zorder=1)
    ax.axhspan(1.0, 2.3, color=C_GOAL, alpha=0.15, lw=0, zorder=0)
    ax.add_patch(Circle((0, 0), 2.0, fill=False, ls=":", color=C_WALL, lw=0.6))
    p1 = (np.sin(th1), -np.cos(th1))
    p2 = (p1[0] + np.sin(th1 + th2), p1[1] - np.cos(th1 + th2))
    ax.plot([0, p1[0], p2[0]], [0, p1[1], p2[1]], "-", color=C_AGENT, lw=2, solid_capstyle="round")
    ax.plot(*p2, "o", color=C_AGENT, ms=4)
    for q in ((0, 0), p1):
        ax.plot(*q, "o", color="white", mec=C_AGENT, ms=4, zorder=5)
    ax.set_xlim(-2.3, 2.3), ax.set_ylim(-2.3, 2.3)


def draw_mc(ax, small=False):
    """Track height 0.45 sin(3x) + 0.55 (as Gym draws it), goal x ≥ 0.45, hilltop x = π/6, start interval
    [−0.6, −0.4]. small: shorter labels for the row of four problems."""
    from matplotlib.patches import Polygon
    from gradefe.efe import envs
    fs, top_lab = (5.5, "hilltop\nπ/6") if small else (6.5, "hilltop\nx = π/6")
    h = lambda x: 0.45 * np.sin(3 * x) + 0.55                                   # noqa: E731
    x = np.linspace(envs.MC_X_MIN, envs.MC_X_MAX, 400)
    ax.plot(x, h(x), "-", color=C_WALL, lw=1.4, zorder=2)
    xg = np.linspace(envs.MC_GOAL, envs.MC_X_MAX, 50)
    ax.fill_between(xg, h(xg), h(xg) + 0.12, color=C_GOAL, alpha=0.3, lw=0, zorder=1)
    ax.plot([envs.MC_GOAL] * 2, [h(envs.MC_GOAL), h(envs.MC_GOAL) + 0.22], "-", color=C_GOAL, lw=1.2, zorder=3)
    ax.plot(envs.MC_GOAL, h(envs.MC_GOAL) + 0.22, ">", color=C_GOAL, ms=5, zorder=3)
    if small:
        ax.annotate("goal x = 0.45", (envs.MC_GOAL, h(envs.MC_GOAL) + 0.16), xytext=(-3, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=fs, color=C_GOAL)
    else:
        ax.annotate("goal x = 0.45", (envs.MC_GOAL, h(envs.MC_GOAL) + 0.22), xytext=(-60, 4),
                    textcoords="offset points", fontsize=fs, color=C_GOAL)
    xt = np.pi / 6
    ax.plot([xt, xt], [0.0, h(xt)], ":", color="0.45", lw=0.8, zorder=1)
    ax.text(xt - 0.03, 0.42, top_lab, ha="right", va="center", fontsize=fs, color="0.35")
    ax.plot([envs.MC_X_MIN] * 2, [0.0, h(envs.MC_X_MIN) + 0.15], "-", color=C_WALL, lw=2.5, solid_capstyle="butt")
    xs = np.linspace(-0.6, -0.4, 20)
    ax.plot(xs, h(xs) - 0.04, "-", color=C_AGENT, lw=2.2, alpha=0.35, solid_capstyle="butt")
    ax.annotate("start", (-0.5, h(-0.5) - 0.05), xytext=(0, -9), textcoords="offset points", ha="center",
                fontsize=fs, color=C_AGENT)
    xc = -0.95                                                                  # car mid-swing on the left slope
    ang = np.arctan(0.45 * 3 * np.cos(3 * xc))
    c, sn = np.cos(ang), np.sin(ang)
    w, hh = 0.14, 0.06                      # car size: drawing only (the model is a point on the track)
    box = np.array([[-w / 2, 0], [w / 2, 0], [w / 2, hh], [-w / 2, hh]]) @ np.array([[c, -sn], [sn, c]]).T
    ax.add_patch(Polygon(box + [xc, h(xc)], closed=True, color=C_AGENT, zorder=4))
    ax.set_xlim(-1.28, 0.68), ax.set_ylim(-0.08, 1.25)


def fig_environments(plt):
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 1.8), constrained_layout=True)
    draw_pendulum(axs[0]), draw_mc(axs[1], small=True), draw_acrobot(axs[2]), draw_cartpole(axs[3])
    for ax, lab in zip(axs, ["(a) pendulum", "(b) mountain car", "(c) acrobot", "(d) cart-pole"]):
        _bare(ax)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_box_aspect(0.8)
        ax.set_title(lab, fontsize=8)
    save(fig, "environments")
    plt.close(fig)


def fig_mountain_car(plt):
    fig, ax = plt.subplots(figsize=(3.0, 2.0), constrained_layout=True)
    draw_mc(ax)
    ax.set_aspect("equal")
    ax.set_yticks([])
    ax.set_xticks([-1.2, -0.6, 0.0, 0.6])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x", fontsize=8)
    ax.grid(False)
    for k in ("left", "top", "right"):
        ax.spines[k].set_visible(False)
    save(fig, "mountain_car")
    plt.close(fig)


# ------------------------------------------------------------------------------------------ learning curves
def fig_curves(plt):
    """Fraction of steps in the goal region per episode (mean over seeds 0-9) against environment steps. SAC and
    MBPO: the evaluation episode after each training episode. Grey: the random policy."""
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.3), constrained_layout=True)
    for ax, p in zip(axs, PB.SPARSE):
        H = PB.ep_len(p)
        x = np.arange(R.EPISODES + 1) * H
        for m, st in STYLE.items():
            if m == "pets_bonus" and A.best_bonus_beta(p) == 0:      # best weight 0: the same runs as PETS
                continue
            rs = A.cell(m, p)
            if not rs:
                continue
            y = np.mean([[h["success_frac"] for h in r["history"][:R.EPISODES]] for r in rs], 0)
            ax.plot(x, np.r_[0.0, y], ls=st["ls"], color=st["color"], marker=st["marker"], ms=2.5, lw=1.2)
        ax.axhline(np.mean([r["success_frac"] for r in R.random_reference(p)]), color="0.55", lw=0.9, ls=":")
        ax.set_xlim(0, R.EPISODES * H)
        ax.set_ylim(-0.02, 1.0)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v else "0"))
        ax.set_title(TITLE[p], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("environment steps", fontsize=8)
    axs[0].set_ylabel("fraction of steps in goal", fontsize=8)
    handles = [Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3, label=st["label"])
               for st in STYLE.values()] + [Line2D([], [], color="0.55", ls=":", label="Random")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False, fontsize=6.5, columnspacing=0.9,
               handlelength=1.8)
    save(fig, "curves")
    plt.close(fig)


def main(cmd="all", args=()):
    plt = setup_mpl()
    figs = {"environments": fig_environments, "mountain_car": fig_mountain_car, "curves": fig_curves}
    if cmd in ("", "all"):
        for f in figs.values():
            f(plt)
    elif cmd in figs:
        figs[cmd](plt)
    else:
        raise SystemExit(__doc__)

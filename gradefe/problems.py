"""The control problems of the paper: environment, preference, episode length and success test.

The F_EFE agent and the baselines read the same table, so every method solves the same problem.

Problem       Environment                  Preference                   H     Success test (true state)
pend_sparse   pendulum swing-up            sparse, upright              300   |θ| < 0.2 in ≥ 80% of the last 100 steps
pend_dense    pendulum swing-up            dense                        300   as pend_sparse
mc_sparse     continuous mountain car      sparse, x = 0.45             400   x ≥ 0.45 at some step
acrobot       acrobot, continuous torque   sparse, tip above the line   500   tip height > 1 at some step
cp_sparse     cart-pole swing-up           sparse, upright              400   |θ| < 0.2 in ≥ 80% of the last 100 steps
cp_dense      cart-pole swing-up           dense                        400   as cp_sparse
cp_narrow     cart-pole swing-up           sparse, upright and centred  400   as cp_sparse and |x| < 0.3

The paper's main metric is `success_frac`, the fraction of the steps of an episode in the goal region; `primary` is the
statistic of the success test, which the paper reports in App. D.
"""
import numpy as np

from gradefe.efe import envs

PROBLEMS = {
    "pend_sparse": dict(env="pendulum", task=("swingup_task", ("sparse",)), ep_len=300, kind="upright_pend"),
    "pend_dense": dict(env="pendulum", task=("swingup_task", ("dense",)), ep_len=300, kind="upright_pend"),
    "mc_sparse": dict(env="mountain_car_continuous", task=("mountain_car_task", ("sparse",)), ep_len=400, kind="mc"),
    "acrobot": dict(env="acrobot", task=("acrobot_task", ()), ep_len=500, kind="acrobot"),
    "cp_sparse": dict(env="cartpole_swingup", task=("cartpole_task", ("sparse",)), ep_len=400, kind="upright_cp"),
    "cp_dense": dict(env="cartpole_swingup", task=("cartpole_task", ("dense",)), ep_len=400, kind="upright_cp"),
    "cp_narrow": dict(env="cartpole_swingup", task=("cartpole_narrow_task", ()), ep_len=400, kind="cp_narrow"),
}
SPARSE = ("pend_sparse", "mc_sparse", "acrobot", "cp_sparse")
DENSE = ("pend_dense", "cp_dense")


def env_task(problem):
    """(env, task) of a problem."""
    P = PROBLEMS[problem]
    return getattr(envs, P["env"])(), getattr(envs, P["task"][0])(*P["task"][1])


def ep_len(problem):
    return PROBLEMS[problem]["ep_len"]


def kind(problem):
    return PROBLEMS[problem]["kind"]


def success_row(kind, s):
    """Per-episode metrics of a true-state trajectory s [ep_len, d_s]."""
    if kind == "upright_pend":
        ok = np.abs(s[:, 0]) < 0.2
        return dict(primary=float(ok[-100:].mean()), success_frac=float(ok.mean()),
                    max_cos=float(np.cos(s[:, 0]).max()), first_success_step=int(np.argmax(ok)) if ok.any() else None)
    if kind == "upright_cp":
        ok = np.abs(s[:, 2]) < 0.2
        return dict(primary=float(ok[-100:].mean()), success_frac=float(ok.mean()),
                    max_cos=float(np.cos(s[:, 2]).max()), max_abs_x=float(np.abs(s[:, 0]).max()),
                    frac_at_wall=float((np.abs(s[:, 0]) >= envs.CP_X_LIM - 1e-6).mean()),
                    first_success_step=int(np.argmax(ok)) if ok.any() else None)
    if kind == "mc":
        ok = s[:, 0] >= envs.MC_GOAL
        return dict(primary=float(ok.any()), success_frac=float(ok.mean()), max_x=float(s[:, 0].max()),
                    min_x=float(s[:, 0].min()), max_abs_v=float(np.abs(s[:, 1]).max()),
                    first_success_step=int(np.argmax(ok)) if ok.any() else None)
    if kind == "cp_narrow":
        ok = (np.abs(s[:, 2]) < 0.2) & (np.abs(s[:, 0]) < envs.CP_NARROW_X_TOL)
        up = np.abs(s[:, 2]) < 0.2
        return dict(primary=float(ok[-100:].mean()), success_frac=float(ok.mean()), upright_frac=float(up.mean()),
                    upright_last100=float(up[-100:].mean()), max_cos=float(np.cos(s[:, 2]).max()),
                    max_abs_x=float(np.abs(s[:, 0]).max()),
                    frac_at_wall=float((np.abs(s[:, 0]) >= envs.CP_X_LIM - 1e-6).mean()),
                    first_success_step=int(np.argmax(ok)) if ok.any() else None)
    if kind == "acrobot":
        h = -np.cos(s[:, 0]) - np.cos(s[:, 0] + s[:, 1])
        ok = h > envs.AB_LINE
        return dict(primary=float(ok.any()), success_frac=float(ok.mean()), last100_above=float(ok[-100:].mean()),
                    max_height=float(h.max()), mean_height=float(h.mean()),
                    first_success_step=int(np.argmax(ok)) if ok.any() else None)
    raise ValueError(kind)


def success_threshold(kind):
    """Statistic needed for success: 1 for the reach-once tests (mc, acrobot), 0.8 for the hold tests."""
    return 1.0 if kind in ("mc", "acrobot") else 0.8


def success_of(kind, hist):
    """Success of a run: the success test on its last episode."""
    return bool(hist[-1]["primary"] >= success_threshold(kind))

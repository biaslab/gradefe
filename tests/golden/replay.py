"""Replay the start of paper runs with the current code and compare with the stored trajectories bit for bit.

    python tests/golden/replay.py CASE        # exit 1 on any difference

The stored trajectories (paper_runs.npz) are the true states and actions of the paper runs. Bit-exact agreement needs
float32 (GRADEFE_X64=0), NPROC=1, and the software versions and CPU architecture of the paper runs (uv.lock,
Apple silicon); on other platforms floating-point differences are expected.
"""
import os
import sys
import tempfile

os.environ["GRADEFE_X64"] = "0"
os.environ.setdefault("NPROC", "1")
os.environ["GRADEFE_RESULTS"] = tempfile.mkdtemp()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import numpy as np  # noqa: E402

import gradefe  # noqa: F401,E402


def agent(problem, cond):
    from gradefe.experiments import runs
    runs.run_agent(problem, cond, 0, episodes=1)
    z = np.load(runs.run_name("agent", problem, 0, cond, 1) + ".npz")
    return {"s": z["s"][0], "u": z["u"][0]}


def pets_bonus():
    from gradefe.baselines.common import get_problem
    from gradefe.baselines.pets import PETS, Config
    _, traj = PETS(get_problem("pend_sparse"), Config(), max_episodes=10, beta=10.0, bonus_n=1).run(0, 2, log=print)
    return {"s": np.stack([t[0] for t in traj]), "u": np.stack([t[1] for t in traj])}


def sac():
    from gradefe.experiments import runs
    runs.run_baseline("sac", "pend_sparse", 0)
    z = np.load(runs.run_name("sac", "pend_sparse", 0) + ".npz")
    return {k: z[k] for k in ("s", "u", "s_eval", "u_eval")}


CASES = {"agent_pend_sparse_all": lambda: agent("pend_sparse", "all"),
         "agent_acrobot_pref": lambda: agent("acrobot", "pref"),
         "agent_pend_sparse_b0.3": lambda: agent("pend_sparse", "b0.3"),
         "pets_bonus_pend_sparse_b10": pets_bonus,
         "sac_pend_sparse": sac}


def diff(case):
    ref = np.load(os.path.join(HERE, "paper_runs.npz"))
    out = []
    for k, v in CASES[case]().items():
        a = ref[f"{case}/{k}"]
        if a.shape != v.shape or a.dtype != v.dtype or a.tobytes() != v.tobytes():
            out.append(f"{case}/{k}: differs (max |Δ| {np.abs(a.astype(float) - v.astype(float)).max():.3g})"
                       if a.shape == v.shape else f"{case}/{k}: shape {v.shape} vs {a.shape}")
    return out


if __name__ == "__main__":
    d = diff(sys.argv[1])
    print("\n".join(d) if d else f"{sys.argv[1]}: bitwise identical")
    sys.exit(1 if d else 0)

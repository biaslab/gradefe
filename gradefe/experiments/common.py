"""Paths and small helpers shared by the experiments.

    results/runs/<method>/...     one JSON record and one NPZ of trajectories per run
    results/checkpoints/...       agent states after selected episodes (heatmaps, convergence)
    results/paper/...             summary, tables and figures of the paper

The root is $GRADEFE_RESULTS (default: results/ in the repository). Every JSON written with `dump` carries a
"provenance" entry: git commit, whether the tree had uncommitted changes, UTC time and package versions.
"""
import datetime
import functools
import json
import os
import platform
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.abspath(os.environ.get("GRADEFE_RESULTS", os.path.join(ROOT, "results")))
PACKAGES = ("jax", "jaxlib", "numpy", "scipy", "optax", "matplotlib")


def path(*parts):
    """Path under the results root; creates the parent directory."""
    p = os.path.join(RESULTS, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _git(*args):
    try:
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, timeout=30)
        return p.stdout.decode().strip() if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


@functools.lru_cache(maxsize=None)
def _versions():
    from importlib import metadata
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def provenance():
    status = _git("status", "--porcelain", "--untracked-files=no")
    return dict(commit=_git("rev-parse", "HEAD"), dirty=bool(status) if status is not None else None,
                timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                versions=dict(_versions()), argv=list(sys.argv))


def dump(obj, p):
    """JSON (numpy arrays as lists) with a provenance entry."""
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        json.dump({**obj, "provenance": provenance()}, f, indent=1, default=lambda o: np.asarray(o).tolist())


def load(p):
    with open(p) as f:
        return json.load(f)


def kwargs(args):
    """k=v command-line options -> dict, values parsed as int, float or string."""
    out = {}
    for a in (a for a in args if "=" in a):
        k, v = a.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


def positional(args):
    return [a for a in args if "=" not in a]

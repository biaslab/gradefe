"""The paper's experiments, one command line: python -m gradefe.experiments COMMAND [ARGS].

    run ...        one run of the agent or a baseline (runs.py)
    jobs [GROUP]   the run commands of the paper that have not been run yet (runs.py)
    analysis       every number and table of the paper from the runs (analysis.py)
    figures        the figures of the paper (figures.py)
    heatmaps       information gain over the state space of the pendulum (heatmaps.py)
    convergence    convergence of the per-step plan (convergence.py)

Run from the repository root. Outputs go to results/ ($GRADEFE_RESULTS).
"""

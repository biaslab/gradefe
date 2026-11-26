# Planning with Expected Free Energy in Learned World Models

Code for the paper *Planning with Expected Free Energy in Learned World Models* (Wouter W. L. Nuijten and Bert de
Vries). The agent plans by gradient descent on the expected free energy functional F_EFE through a learned world
model with neural features and Bayesian last layers. It has no value function and no learned policy, and the task
enters only as a preference over observations. The repository contains the agent, the baselines it is compared with
(PETS, PETS with an ensemble-disagreement bonus, MBPO and SAC), and the scripts that produce every number, table and
figure in the paper.

## Install

```
uv sync
uv run pytest -m "not slow"        # unit tests (float64)
```

Python 3.12 and JAX on CPU. The paper runs are single-threaded float32 CPU runs (one process per run).

## Layout

```
gradefe/
  efe/           the agent
    world.py       world model: neural features, Bayesian last layers, closed-form entropies and information gains
    perception.py  amortised filter, sequence ELBO, exact update of q(θ)
    objective.py   per-step planning cost of F_EFE
    imagine.py     planner: simulated trajectories and gradient descent on the action posterior
    agent.py       online agent: perceive, plan, act, learn
    configs.py     the paper configuration and key schedule
    envs.py        pendulum, mountain car, acrobot and cart-pole with their preferences
  baselines/     PETS (with the optional bonus), MBPO, SAC, greedy evaluation of SAC and MBPO
  problems.py    the control problems: environment, preference, episode length and success test
  experiments/   runs, analysis, figures, heatmaps, planner convergence
tests/           unit tests and bit-exact replays of paper runs
```

## Run the agent

```
uv run python -m gradefe.experiments run agent pend_sparse all 0
```

runs the agent on the sparse pendulum for 10 episodes from scratch with seed 0 (about 5 minutes on one core) and
writes `results/runs/agent/pend_sparse_all_s0.json` with one row per episode. `all` is the full F_EFE agent, `pref`
the agent without the epistemic terms, and `b<β>` the agent with the epistemic terms scaled by β. The problems are
`pend_sparse`, `mc_sparse`, `acrobot`, `cp_sparse`, `pend_dense`, `cp_dense` and `cp_narrow`
(`gradefe/problems.py`).

## Reproduce the paper

1. List the runs:

   ```
   python -m gradefe.experiments jobs > jobs.txt
   ```

   Each line is one independent single-threaded run, to be run from the repository root inside the environment
   (`source .venv/bin/activate`). Run them in parallel with any job runner, for example
   `parallel -j 16 < jobs.txt`. The PETS + bonus runs at the selected weight depend on the weight grid (seeds 0-5):
   run the list, then call `jobs` again for the remaining lines. In total the runs take roughly 200 CPU-hours. A
   10-episode run takes about 5-10 minutes for the agent, 1 minute for SAC, 10 minutes for MBPO and 25-70 minutes
   for PETS.

2. Compute the results:

   ```
   python -m gradefe.experiments analysis                     # results/paper/summary.json, tables.tex
   python -m gradefe.experiments figures                      # results/paper/figures/
   python -m gradefe.experiments heatmaps                     # Fig. 3 and its medians
   python -m gradefe.experiments convergence measure pend_sparse 0     # also seed 1 and mc_sparse
   python -m gradefe.experiments convergence report
   ```

`results/paper/summary.json` holds every number of the results section and the appendix: Table 1, the
probabilities of superiority, the Mann-Whitney and Fisher tests with Holm corrections, the success counts, the
preference-scale table, the 100-episode runs, the state-space coverage and the mountain-car details.

A run is deterministic given its seed and platform. The paper's runs were made on Apple silicon and on a Linux
cluster with the package versions in `uv.lock`; on the same platform a run reproduces the paper's trajectories bit for
bit (`tests/golden` checks five of them), and on another platform it agrees up to floating-point differences, which
can grow over an episode and change individual trajectories. The agent's learning buffer has a fixed capacity of 10
episodes (100 for the 100-episode runs) because its size changes the float32 reduction order.

## Tests

```
uv run pytest -m "not slow"          # fast unit tests
uv run pytest                        # all unit tests
uv run pytest tests/golden -m golden # bit-exact replays of paper runs (minutes)
```

## Citation

```
@misc{nuijten2026planning,
  title  = {Planning with Expected Free Energy in Learned World Models},
  author = {Nuijten, Wouter W. L. and de Vries, Bert},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

MIT (see `LICENSE`).

"""The paper configuration: agent, world model, buffer capacity and key schedule.

Agent      agent.Config defaults; only the episode length (per problem) and the buffer capacity are set per run.
Model      PAPER_MODEL: feature networks with 3 hidden layers of 64 and 32 output features, initial σ_x = 0.1, prior
           precision α = 1, filter with 64 hidden units, latent dimension d_x = d_y.
Capacity   CAPACITY_EPISODES = 10. The learning buffer is padded to max_episodes · ep_len / chunk chunks, and its size
           changes the float32 reduction order of the ELBO gradients, so a run reproduces the paper runs bit for bit
           only with this capacity, whatever the number of episodes run. Runs of more than 10 episodes use a capacity
           equal to their number of episodes.
Terms      TERMS["all"]: the full F_EFE agent; TERMS["pref"]: the preference-only agent.

Key schedule:
    init_key(seed)        = PRNGKey(seed)                     initial networks
    episode_key(seed, e)  = fold_in(PRNGKey(seed + 777), e)   everything inside episode e
The baselines (gradefe.baselines) take the initial state of episode e from episode_key(seed, e), so every method
starts from the same s_0 and y_0, and seed their own learners with fixed offsets (baselines.common).
"""
import jax

from . import agent
from .objective import ALL_TERMS
from .world import BLLWorldModel

PAPER_MODEL = dict(k=32, hidden=64, depth=3, sigma_x=0.1, alpha=1.0, enc_hidden=64)
CAPACITY_EPISODES = 10
TERMS = {"all": tuple(ALL_TERMS), "pref": ("pref",)}
SEED_OFFSET_EPISODES = 777


def init_key(seed):
    """Key of the agent's initial state."""
    return jax.random.PRNGKey(seed)


def episode_key(seed, e):
    """Key of episode e of run `seed`."""
    return jax.random.fold_in(jax.random.PRNGKey(seed + SEED_OFFSET_EPISODES), e)


def paper_world(d_x, d_u, d_y):
    M = PAPER_MODEL
    return BLLWorldModel(d_x, d_u, d_y, k_phi=M["k"], k_psi=M["k"], hidden=M["hidden"], depth=M["depth"],
                         sigma_x=M["sigma_x"], alpha=M["alpha"])


def paper_agent(env, task, ep_len, terms=TERMS["all"], max_episodes=CAPACITY_EPISODES):
    """The paper's agent on (env, task). Returns (model, cfg, agent)."""
    m = paper_world(env.d_y, env.d_u, env.d_y)
    cfg = agent.Config(ep_len=ep_len, max_episodes=max_episodes)
    return m, cfg, agent.OnlineAgent(m, env, task, terms, cfg, enc_hidden=PAPER_MODEL["enc_hidden"])

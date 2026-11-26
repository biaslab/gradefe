"""Per-step planning cost of F_EFE under the constrained variational family.

    ℓ_t = −log p̂(y_t) − H[x_t | x_{t−1}, u_t] + 2 H[y_t | x_t, θ] − H[y_t | x_t]

The cost is split into four named terms:

    pref = −log p̂(y_t)                       negative log preference
    dyn  = −H[x_t | x_{t−1}, u_t]            −(transition noise entropy + information gain about θ_dyn)
    amb  =  H[y_t | x_t, θ]                  ambiguity (constant under a homoscedastic observation model)
    nov  =  H[y_t | x_t, θ] − H[y_t | x_t]   −(information gain about θ_obs)

`terms` selects which of them enter the cost. ("pref", "dyn", "amb", "nov") is the full F_EFE agent and ("pref",)
the preference-only agent. An entry may also be a pair (name, weight); `beta_terms(β)` multiplies the three epistemic
terms by β. Multiplying them by β has the same minimiser as a preference with temperature τ = β (paper, Sec. 3.2),
which is how the preference-scale experiment is run. F_EFE itself has no weights; β = 1 is the default cost bit for
bit.
"""
import jax.numpy as jnp

ALL_TERMS = ("pref", "dyn", "amb", "nov")


def step_terms(model, params, task, x_prev, u, x, y):
    hc = model.obs_cond_entropy(params, x)
    return {
        "pref": -task.log_pref(y),
        "dyn": -model.dyn_entropy(params, x_prev, u),
        "amb": hc,
        "nov": hc - model.obs_marg_entropy(params, x),
    }


def beta_terms(beta):
    """−log p̂ + β·(dyn + amb + nov): the epistemic terms scaled by β."""
    beta = float(beta)
    return ("pref",) + tuple((k, beta) for k in ALL_TERMS[1:])


def check_terms(terms):
    for k in terms:
        name = k[0] if isinstance(k, tuple) else k
        if name not in ALL_TERMS or (isinstance(k, tuple) and len(k) != 2):
            raise ValueError(k)


def combine(t, terms):
    """Sum over `terms` of t[name] (entry "name") or weight·t[name] (entry (name, weight)), in the given order."""
    return sum((k[1] * jnp.asarray(t[k[0]])) if isinstance(k, tuple) else jnp.asarray(t[k]) for k in terms)


def step_cost(model, params, task, x_prev, u, x, y, terms=ALL_TERMS):
    t = step_terms(model, params, task, x_prev, u, x, y)
    check_terms(terms)
    return combine(t, terms)

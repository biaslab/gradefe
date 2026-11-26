"""Baselines in JAX: PETS (with an optional ensemble-disagreement bonus), MBPO and SAC.

Every method sees the same observations, action bounds, episode lengths, initial states and reward
r_t = log p̂(y_{t+1}) as the F_EFE agent (baselines.common).
"""

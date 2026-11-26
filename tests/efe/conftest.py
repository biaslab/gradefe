"""Fast tier for tests/efe: `pytest tests/efe -m "not slow"`. The tests named below take more than about 5 s each and
are marked `slow` here, so the test files need no marks; the full run (`pytest tests/efe`) includes them. The
precision is set in tests/conftest.py (float64)."""
import pytest

SLOW = {
    "test_beta_agent_episode_bitwise", "test_beta_rollout_closed_and_plan_equivalence",
    "test_agent_steps_learn_refilter", "test_agent_learned_noise_smoke", "test_agent_closed_loop_smoke",
    "test_learn_buffer_capacity_is_enforced", "test_plan_n_starts_returns_the_lowest_crn_candidate",
    "test_elbo_kl_scaling_and_grad",
}


def pytest_collection_modifyitems(config, items):
    for it in items:
        if it.originalname in SLOW or it.name in SLOW:
            it.add_marker(pytest.mark.slow)

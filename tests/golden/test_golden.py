"""Bit-exact replays of paper runs (replay.py). Selected with `pytest tests/golden -m golden`."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CASES = ["agent_pend_sparse_all", "agent_acrobot_pref", "agent_pend_sparse_b0.3", "pets_bonus_pend_sparse_b10",
         "sac_pend_sparse"]


@pytest.mark.golden
@pytest.mark.parametrize("case", CASES)
def test_replay_is_bitwise_identical(case):
    env = {**os.environ, "GRADEFE_X64": "0", "NPROC": "1"}
    p = subprocess.run([sys.executable, os.path.join(HERE, "replay.py"), case], capture_output=True, text=True,
                       env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]

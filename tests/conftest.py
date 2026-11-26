"""Test precision: float64 (the package default is float32, see gradefe/__init__.py). The closed forms and Monte
Carlo estimates are compared at tolerances set for float64; `GRADEFE_X64=0 pytest tests` runs in float32."""
import os

os.environ.setdefault("GRADEFE_X64", "1")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about 5 s; excluded from the fast tier")

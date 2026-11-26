"""The golden replays are skipped unless the marker expression selects `golden`."""
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "golden: bit-exact float32 replays of paper runs (minutes)")


def pytest_collection_modifyitems(config, items):
    if "golden" in (config.option.markexpr or ""):
        return
    skip = pytest.mark.skip(reason="select with -m golden")
    for it in items:
        if "golden" in it.keywords:
            it.add_marker(skip)

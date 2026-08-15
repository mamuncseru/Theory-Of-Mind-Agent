"""Smoke tests: the package imports and the layers exist."""

import importlib

import pytest

LAYERS = ["tommind.world", "tommind.agents", "tommind.tom", "tommind.eval"]


def test_version():
    import tommind

    assert tommind.__version__


@pytest.mark.parametrize("name", LAYERS)
def test_layer_imports(name):
    assert importlib.import_module(name) is not None

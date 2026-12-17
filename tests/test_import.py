"""Smoke tests: the package and its core modules import."""

import importlib

import pytest

import cricksaw_analysis


def test_version():
    assert isinstance(cricksaw_analysis.__version__, str)


@pytest.mark.parametrize(
    "module",
    ["atlas_utils", "cricksaw_to_flexilims", "io", "main"],
)
def test_import_core_modules(module):
    importlib.import_module(f"cricksaw_analysis.{module}")

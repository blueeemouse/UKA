"""Compatibility alias for the method's former import path."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ragbench.methods.instructrag.instructrag_controlled")

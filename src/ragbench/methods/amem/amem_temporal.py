"""Compatibility alias for TCR's former implementation path."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("ragbench.methods.tcr.amem_temporal")

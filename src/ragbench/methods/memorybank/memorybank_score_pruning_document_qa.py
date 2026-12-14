"""Compatibility alias for the method variant.

The implementation lives in ragbench.methods.ssr.
"""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ragbench.methods.ssr.memorybank_score_pruning_document_qa")

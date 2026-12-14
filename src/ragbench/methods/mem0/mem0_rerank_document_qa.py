"""Compatibility alias for the method variant.

The implementation lives in ragbench.methods.rsr.
"""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ragbench.methods.rsr.mem0_rerank_document_qa")

"""Compatibility alias for the method's former import path."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ragbench.methods.mem0.mem0_rerank_document_qa")

"""Compatibility alias for the method's former import path."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("ragbench.methods.memorybank.memorybank_score_pruning_document_qa")

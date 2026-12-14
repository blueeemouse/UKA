"""Compatibility alias for Mem0-G's former path."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("ragbench.methods.mem0_g.mem0_g_document_qa")

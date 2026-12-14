"""Compatibility entry point for Mem0-G."""
import importlib
import runpy
import sys
if __name__ == "__main__":
    runpy.run_module("ragbench.methods.mem0_g.run_mem0_g_longmemeval", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("ragbench.methods.mem0_g.run_mem0_g_longmemeval")

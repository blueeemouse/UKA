"""Compatibility entry point for SSR."""
import runpy
if __name__ == "__main__":
    runpy.run_module("ragbench.methods.ssr.run_memorybank_score_pruning_longmemeval", run_name="__main__")

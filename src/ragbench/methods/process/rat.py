"""Compatibility alias for the RAT module's former import path."""
import sys

from ragbench.methods.rat import method as _method

sys.modules[__name__] = _method

"""Category 3: Memory / persistent state RAG.

Includes: MemGPT/Letta, Mem0, Mem0Graph, Zep, HippoRAG, MemoryBank.
"""
from .dummy_memory import DummyMemoryMethod
from .letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod
from .amem import AMemConfig, AMemMemoryMethod
from .mem0 import Mem0Config, Mem0MemoryMethod
from .mem0_g import Mem0GConfig, Mem0GMemoryMethod
from .memorybank import MemoryBankConfig, MemoryBankMemoryMethod
from .memoryos import MemoryOSConfig, MemoryOSMemoryMethod
from .zep import ZepConfig, ZepMemoryMethod

# MemoChat has an optional tiktoken dependency.  Keep importing the lighter
# memory adapters in method-specific environments that do not install
# MemoChat's extras (for example the Mem0 environment).
try:
    from .memochat import MemoChatConfig, MemoChatMemoryMethod
    from .memochat_memoryin import MemoChatMemoryInStyleMethod
except ModuleNotFoundError as exc:
    if exc.name != "tiktoken":
        raise

__all__ = [
    "DummyMemoryMethod",
    "AMemConfig",
    "AMemMemoryMethod",
    "Mem0Config",
    "Mem0MemoryMethod",
    "Mem0GConfig",
    "Mem0GMemoryMethod",
    "MemoryBankConfig",
    "MemoryBankMemoryMethod",
    "MemoryOSConfig",
    "MemoryOSMemoryMethod",
    "ZepConfig",
    "ZepMemoryMethod",
    "MemGPTLettaConfig",
    "MemGPTLettaMemoryMethod",
]

if "MemoChatMemoryMethod" in globals():
    __all__.extend(["MemoChatConfig", "MemoChatMemoryMethod", "MemoChatMemoryInStyleMethod"])

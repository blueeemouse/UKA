"""Category 3: Memory / persistent state RAG.

Includes: MemGPT/Letta, Mem0, Mem0Graph, Zep, HippoRAG, MemoryBank.
"""
from .dummy_memory import DummyMemoryMethod
from .letta import MemGPTLettaConfig, MemGPTLettaMemoryMethod
from .amem import AMemConfig, AMemMemoryMethod
from .amem_temporal import (
    AMemTemporalConfig,
    AMemTemporalDocumentQAConfig,
    AMemTemporalDocumentQAMethod,
    AMemTemporalMethod,
    AMemNoLinkTemporalConfig,
    AMemNoLinkTemporalDocumentQAConfig,
    AMemNoLinkTemporalDocumentQAMethod,
    AMemNoLinkTemporalMethod,
)
from .mem0 import Mem0Config, Mem0MemoryMethod
from .mem0_legacy import Mem0LegacyConfig, Mem0LegacyMemoryMethod
from .mem0_g import Mem0GConfig, Mem0GMemoryMethod
from .memorybank import MemoryBankConfig, MemoryBankMemoryMethod
from .memoryos import MemoryOSConfig, MemoryOSMemoryMethod
from .magma import MAGMAConfig, MAGMADocumentQAConfig, MAGMADocumentQAMethod, MAGMAMemoryMethod
from .zep import ZepConfig, ZepMemoryMethod
from .zep_no_temporal_versioning import ZepNoTemporalVersioningConfig, ZepNoTemporalVersioningMethod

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
    "AMemNoLinkTemporalConfig",
    "AMemNoLinkTemporalMethod",
    "AMemNoLinkTemporalDocumentQAConfig",
    "AMemNoLinkTemporalDocumentQAMethod",
    "AMemTemporalConfig",
    "AMemTemporalMethod",
    "AMemTemporalDocumentQAConfig",
    "AMemTemporalDocumentQAMethod",
    "Mem0Config",
    "Mem0MemoryMethod",
    "Mem0LegacyConfig",
    "Mem0LegacyMemoryMethod",
    "Mem0GConfig",
    "Mem0GMemoryMethod",
    "MemoryBankConfig",
    "MemoryBankMemoryMethod",
    "MemoryOSConfig",
    "MemoryOSMemoryMethod",
    "MAGMAConfig",
    "MAGMAMemoryMethod",
    "MAGMADocumentQAConfig",
    "MAGMADocumentQAMethod",
    "ZepConfig",
    "ZepMemoryMethod",
    "ZepNoTemporalVersioningConfig",
    "ZepNoTemporalVersioningMethod",
    "MemGPTLettaConfig",
    "MemGPTLettaMemoryMethod",
]

if "MemoChatMemoryMethod" in globals():
    __all__.extend(["MemoChatConfig", "MemoChatMemoryMethod", "MemoChatMemoryInStyleMethod"])

"""Compatibility exports for memory methods, loaded only when requested."""
from importlib import import_module

_EXPORTS = {'DummyMemoryMethod': 'dummy_memory', 'MemGPTLettaConfig': 'letta', 'MemGPTLettaMemoryMethod': 'letta', 'AMemConfig': 'amem', 'AMemMemoryMethod': 'amem', 'AMemTemporalConfig': 'amem_temporal', 'AMemTemporalDocumentQAConfig': 'amem_temporal', 'AMemTemporalDocumentQAMethod': 'amem_temporal', 'AMemTemporalMethod': 'amem_temporal', 'AMemNoLinkTemporalConfig': 'amem_temporal', 'AMemNoLinkTemporalDocumentQAConfig': 'amem_temporal', 'AMemNoLinkTemporalDocumentQAMethod': 'amem_temporal', 'AMemNoLinkTemporalMethod': 'amem_temporal', 'AMemNoLinkTemporalPerQueryConfig': 'amem_temporal', 'AMemNoLinkTemporalPerQueryMethod': 'amem_temporal', 'AMemTemporalAmemPromptConfig': 'amem_temporal', 'AMemTemporalAmemPromptMethod': 'amem_temporal', 'Mem0Config': 'mem0', 'Mem0MemoryMethod': 'mem0', 'Mem0LegacyConfig': 'mem0_legacy', 'Mem0LegacyMemoryMethod': 'mem0_legacy', 'Mem0GConfig': 'mem0_g', 'Mem0GMemoryMethod': 'mem0_g', 'MemoryBankConfig': 'memorybank', 'MemoryBankMemoryMethod': 'memorybank', 'MemoryOSConfig': 'memoryos', 'MemoryOSMemoryMethod': 'memoryos', 'MemoryR2Config': 'memory_r2', 'MemoryR2MemoryMethod': 'memory_r2', 'MAGMAConfig': 'magma', 'MAGMADocumentQAConfig': 'magma', 'MAGMADocumentQAMethod': 'magma', 'MAGMAMemoryMethod': 'magma', 'ZepConfig': 'zep', 'ZepMemoryMethod': 'zep', 'ZepNoTemporalVersioningConfig': 'zep_no_temporal_versioning', 'ZepNoTemporalVersioningMethod': 'zep_no_temporal_versioning', 'MemoChatConfig': 'memochat', 'MemoChatMemoryMethod': 'memochat'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value

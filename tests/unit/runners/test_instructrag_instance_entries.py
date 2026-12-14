"""Check instance-specific dispatch without loading the InstructRAG backend."""
import importlib
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from ragbench.methods.instructrag import run_instructrag_instances as suite


@pytest.mark.parametrize('name,variant', [('ir_pr', 'i05'), ('ir_fr', 'i06'), ('efs', 'i07')])
def test_instance_passes_own_factory_to_shared_suite(name, variant, monkeypatch):
    backend = ModuleType('ragbench.methods.instructrag.instructrag_controlled')
    backend.create_instructrag_method = MagicMock(return_value='method')
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    shared = MagicMock(return_value=0)
    monkeypatch.setattr(suite, 'main', shared)
    entry = importlib.import_module(f'ragbench.methods.{name}.runner')
    assert entry.main(['--help']) == 0
    kwargs = shared.call_args.kwargs
    assert kwargs['selected_instance'] == variant
    assert kwargs['method_factory'](model='fake') == 'method'
    backend.create_instructrag_method.assert_called_once_with(variant, model='fake')


def test_selected_instance_rejects_other_variant_before_loading_backend(tmp_path):
    with pytest.raises(SystemExit) as exc:
        suite.main(['--config', str(tmp_path / 'unused.yaml'), '--instances', 'i06',
                    '--output-dir', str(tmp_path / 'unused')], selected_instance='i05')
    assert exc.value.code == 2

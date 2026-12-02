import copy

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization.identity_transition import validate_code_transition


def test_code_transition_is_bound_and_rejects_other_changes():
    old = {"search": {"implementation": {"code_digest": "a" * 64}, "model": "frozen", "seed": 0}}
    new = copy.deepcopy(old)
    new["search"]["implementation"]["code_digest"] = "b" * 64
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    validate_code_transition(old, new, binding)
    changed = copy.deepcopy(new)
    changed["search"]["model"] = "different"
    with pytest.raises(ValueError, match="binding mismatch"):
        validate_code_transition(old, changed, binding)
    binding["new_identity_digest"] = digest(changed)
    with pytest.raises(ValueError, match="non-code change"):
        validate_code_transition(old, changed, binding)
    binding["new_identity_digest"] = digest(old)
    with pytest.raises(ValueError, match="distinct implementation"):
        validate_code_transition(old, old, binding)


def test_transition_rejects_json_type_changes_even_when_python_values_compare_equal():
    old = {"search": {"implementation": {"code_digest": "a" * 64}, "seed": 0}}
    new = {"search": {"implementation": {"code_digest": "b" * 64}, "seed": False}}
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    with pytest.raises(ValueError, match="non-code change"):
        validate_code_transition(old, new, binding)

"""Hebe and evaluator contracts share the same neutral immutable container."""

from alphacore.immutable import FrozenMapping as CoreFrozenMapping
from alphacore.immutable import freeze_mapping as core_freeze_mapping

from alphahebe._internal.immutable import FrozenMapping, freeze_mapping


def test_existing_internal_imports_resolve_to_the_core_owner():
    assert FrozenMapping is CoreFrozenMapping
    assert freeze_mapping is core_freeze_mapping

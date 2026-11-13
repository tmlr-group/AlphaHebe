"""Prevent invalid provider replies from becoming empty native annotations."""

from types import SimpleNamespace

import pytest

from examples.text_opt_methods.adamast_acceptance.agreement import _JsonObjectProvider


@pytest.mark.parametrize("response", ['{"errors": [', "{}", "[]"])
def test_diana_agreement_rejects_invalid_json_annotation(response):
    native = pytest.importorskip("adamast.learning.pipeline.agreement")
    provider = SimpleNamespace(name="test", model="test", complete=lambda *args, **kwargs: response)
    checked = _JsonObjectProvider(provider, native.extract_json)

    with pytest.raises(ValueError, match="nonempty JSON object"):
        checked.complete("Observe the trajectory.", response_format="json")


def test_diana_agreement_preserves_native_fenced_json():
    native = pytest.importorskip("adamast.learning.pipeline.agreement")
    response = '```json\n{"errors": [], "no_errors_found": true}\n```'
    provider = SimpleNamespace(name="test", model="test", complete=lambda *args, **kwargs: response)
    checked = _JsonObjectProvider(provider, native.extract_json)

    assert checked.complete("Observe the trajectory.", response_format="json") == response

"""Physical UUIDs must survive launcher validation without widening visibility."""

import pytest

from alphahebe._internal.cuda_devices import cuda_devices

UUID = "GPU-dd8df2a8-c47c-1846-6f44-ab77b0e2ec3c"
OTHER = "GPU-876884d5-6c6e-b47d-3d2f-a968b7cc0246"


@pytest.mark.parametrize("value", ["0", "4,6", UUID, UUID + "," + OTHER])
def test_explicit_device_selection_preserves_order(value):
    assert cuda_devices(value) == tuple(value.split(","))


@pytest.mark.parametrize(
    "value", [None, "", "0,0", UUID + "," + UUID, UUID + ",0", "GPU-dd8", "-1", "all", "0, 1"]
)
def test_implicit_ambiguous_or_duplicate_device_selection_is_refused(value):
    with pytest.raises(ValueError, match="unique physical GPU"):
        cuda_devices(value)

"""Concrete, data-only fixtures; these do not stand in for live model evidence."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphahebe.integrations.diana.benchmarks._evox_native_codec import Codec, WireError, dispatch


def cross_boundary(value):
    return Codec().decode(json.loads(json.dumps(Codec().encode(value), allow_nan=False)))


def test_arrays_tuples_and_nonfinite_values_remain_data():
    array = np.array([[1.5, np.nan], [np.inf, -np.inf]], dtype=np.float64)
    result = cross_boundary((array, {2: [3]}))
    np.testing.assert_equal(result[0], array)
    assert result[0].dtype == np.float64
    assert result[1] == {2: [3]}


def test_dataframe_preserves_strings_nan_index_and_numeric_dtype():
    frame = pd.DataFrame({"text": ["a", None], "number": [2.5, np.nan]}, index=[8, 9])
    pd.testing.assert_frame_equal(cross_boundary(frame), frame)


def test_cpu_tensors_preserve_shapes_and_dtype():
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    result = cross_boundary(tensor)
    assert result.dtype == tensor.dtype
    assert torch.equal(result, tensor)


def test_networkx_graph_preserves_directed_edges_and_numeric_attributes():
    nx = pytest.importorskip("networkx")
    graph = nx.DiGraph()
    graph.add_edge("a", "b", cost=0.25, throughput=3)
    result = cross_boundary(graph)
    assert result.is_directed()
    assert list(result.edges(data=True)) == list(graph.edges(data=True))


def test_prism_returns_the_exact_trusted_input_model_objects():
    @dataclass
    class Model:
        model_name: str
        model_size: int
        req_rate: int
        slo: int
        cur_gpu_id: int

    models = [Model("a", 12, 3, 2, 0), Model("b", 13, 4, 3, 1)]
    host = Codec()
    request = {
        "function": "compute_model_placement",
        "args": host.encode((2, models)),
        "kwargs": host.encode({}),
    }
    candidate = SimpleNamespace(compute_model_placement=lambda count, rows: {0: rows})
    result = host.decode(dispatch(candidate, request))
    assert result[0][0] is models[0]
    assert result[0][1] is models[1]


def test_prism_model_mutations_cannot_change_trusted_verifier_inputs():
    @dataclass
    class Model:
        model_name: str
        model_size: int
        req_rate: int
        slo: int
        cur_gpu_id: int

    model = Model("a", 12, 3, 2, 0)
    host = Codec()

    def placement(count, models):
        models[0].model_size = 0
        models[0].req_rate = 0
        return {0: models}

    wire = dispatch(
        SimpleNamespace(compute_model_placement=placement),
        {
            "function": "compute_model_placement",
            "args": host.encode((1, [model])),
            "kwargs": host.encode({}),
        },
    )
    result = host.decode(wire)
    assert result[0][0] is model
    assert model.model_size == 12
    assert model.req_rate == 3


def test_returned_mutated_array_is_honored_without_mutating_original_input():
    original = np.array([1, 2, 3])
    host = Codec()

    def solve(array):
        array[:] = 7
        return array

    wire = dispatch(
        SimpleNamespace(solve=solve),
        {
            "function": "solve",
            "args": host.encode((original,)),
            "kwargs": host.encode({}),
        },
    )
    np.testing.assert_array_equal(host.decode(wire), [7, 7, 7])
    np.testing.assert_array_equal(original, [1, 2, 3])


def test_cloudcast_returns_only_the_four_verifier_fields():
    topology = SimpleNamespace(
        src="a", dsts=["b"], num_partitions=1, paths={"b": {"0": [["a", "b", {"cost": 1.0}]]}}
    )
    result = cross_boundary(topology)
    result.set_num_partitions(2)
    assert result.num_partitions == 2
    assert result.paths == topology.paths


def test_evolved_reorder_constructs_a_new_instance_for_each_official_call():
    created = []

    class Evolved:
        def __init__(self):
            created.append(self)

        def reorder(self, frame, *, row_stop):
            assert row_stop == 4
            return frame, None

    frame = pd.DataFrame({"a": ["x"]})
    for _ in range(2):
        host = Codec()
        result = dispatch(
            SimpleNamespace(Evolved=Evolved),
            {
                "function": "Evolved.reorder",
                "args": host.encode((frame,)),
                "kwargs": host.encode({"row_stop": 4}),
            },
        )
        pd.testing.assert_frame_equal(host.decode(result)[0], frame)
    assert len(created) == 2


@pytest.mark.parametrize(
    "value",
    [
        {"kind": "pickle", "data": "not-executable"},
        {"kind": "model_ref", "id": "nonexistent"},
        {"kind": "ndarray", "dtype": "object", "data": []},
        {"kind": "mapping", "items": [["a", 1], ["a", 2]]},
    ],
)
def test_unknown_constructors_and_references_are_rejected(value):
    with pytest.raises(WireError):
        Codec().decode(value)

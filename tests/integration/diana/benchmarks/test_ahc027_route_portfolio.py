from pathlib import Path

import pytest

from examples.text_opt_methods.ahc027_evolving import route_portfolio as portfolio


def test_cyclic_dirt_equals_direct_simulation():
    route = [0, 1, 3, 1, 0, 2, 0]
    dirt = [1, 2, 3, 4]
    length = len(route) - 1
    amounts = [0] * len(dirt)
    total = 0
    for step in range(1, 2 * length):
        cell = route[step % length]
        for i, cost in enumerate(dirt):
            amounts[i] = 0 if cell == i else amounts[i] + cost
        if step >= length:
            total += sum(amounts)
    assert portfolio.dirt_numerator(route, dirt) == total


def test_portfolio_expansion_preserves_legality_and_cannot_raise_cost():
    graph = portfolio.passages(3, [b"000"] * 2, [b"00"] * 3)
    dirt = [1, 5, 25, 1, 10, 100, 15, 20, 2]
    baseline = portfolio.best_walk(3, graph, dirt, portfolio.ROUTE_POLICY)
    extended = portfolio.best_walk(
        3,
        graph,
        dirt,
        {
            "variants": [["bfs", "dirtiest", "LRDU", "degree_asc"]],
            "shortcut_windows": [3, 5, 7],
        },
    )
    assert extended[0] == extended[-1]
    assert set(extended) == set(range(9))
    assert all(b in graph[a] for a, b in zip(extended, extended[1:], strict=False))
    assert portfolio.dirt_numerator(extended, dirt) * (len(baseline) - 1) <= (
        portfolio.dirt_numerator(baseline, dirt) * (len(extended) - 1)
    )


def test_policy_edit_is_bounded_and_cannot_modify_the_solver():
    pytest.importorskip("psutil")
    from examples.text_opt_methods.ahc027_evolving.solver import validate_route_source

    template = Path(portfolio.__file__).read_text().strip()
    policy = {"variants": [["bfs", "center", "RUDL", "dirt_asc"]], "shortcut_windows": [3]}
    prefix, _, rest = template.partition("\nROUTE_POLICY = ")
    body = rest.partition("\n")[2]
    candidate = f"{prefix}\nROUTE_POLICY = {policy!r}\n{body}"
    assert validate_route_source(candidate, template) == policy
    with pytest.raises(ValueError, match="single ROUTE_POLICY"):
        validate_route_source(candidate + "\nprint(1)", template)
    with pytest.raises(ValueError, match="shortcut windows"):
        validate_route_source(candidate.replace("[3]", "[99]", 1), template)
    with pytest.raises(ValueError, match="direction letters"):
        validate_route_source(candidate.replace("'RUDL'", "'RRRR'"), template)

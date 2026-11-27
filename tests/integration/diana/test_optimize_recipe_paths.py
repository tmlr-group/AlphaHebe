"""Recipe path resolution belongs to the optimization domain API."""

import json

from alphahebe.integrations.diana.optimization import optimize


def test_run_file_resolves_relative_resources_before_dispatch(tmp_path, monkeypatch):
    recipe = tmp_path / "recipes" / "experiment.json"
    recipe.parent.mkdir()
    config = {
        "method": "aflow",
        "artifact": {"workspace": "../candidate"},
        "optimizer": {"root": "../search", "diagnosis": {"taxonomy_path": "taxonomy.json"}},
    }
    recipe.write_text(json.dumps(config))
    output = tmp_path / "results"
    captured = {}

    def run(parsed, destination, *, resume):
        captured.update(config=parsed, output=destination, resume=resume)
        return {"run_id": "fixture"}

    monkeypatch.setattr(optimize, "run", run)
    monkeypatch.chdir(tmp_path.parent)
    assert optimize.run_file(recipe, output, resume=True) == {"run_id": "fixture"}
    assert captured["output"] == output
    assert captured["resume"] is True
    assert captured["config"]["artifact"]["workspace"] == str(tmp_path / "candidate")
    assert captured["config"]["optimizer"]["root"] == str(tmp_path / "search")
    assert captured["config"]["optimizer"]["diagnosis"]["taxonomy_path"] == str(
        recipe.parent / "taxonomy.json"
    )
    assert json.loads(recipe.read_text()) == config

"""Release dependency resolution and runtime admission must select the same source."""

import json
import re
from importlib.metadata import requires
from importlib.resources import files

from packaging.requirements import Requirement

from alphahebe.integrations.diana.runtime.provenance import ACTIVE_APPROVAL


def selected(name, extra=""):
    candidates = [
        requirement
        for raw in requires("alphahebe")
        if (requirement := Requirement(raw)).name == name
        and (requirement.marker is None or requirement.marker.evaluate({"extra": extra}))
    ]
    assert len(candidates) == 1, candidates
    return candidates[0]


def source(requirement, repository, subdirectory=""):
    suffix = f"#subdirectory={subdirectory}" if subdirectory else ""
    match = re.fullmatch(
        re.escape(f"git+https://github.com/tmlr-group/{repository}.git@")
        + r"([0-9a-f]{40})"
        + re.escape(suffix),
        requirement.url or "",
    )
    assert match, requirement
    return match[1]


def test_core_and_cli_use_the_same_immutable_release():
    core = source(selected("alphacore"), "AlphaCore")
    for extra in ("cli", "dev"):
        assert (
            source(selected("alphacore-cli", extra), "AlphaCore", "alphacore/interfaces/cli")
            == core
        )


def test_diana_installation_matches_the_active_runtime_approval():
    requirement = selected("alphadiana", "diana")
    approval = json.loads(
        files("alphahebe.integrations.diana").joinpath(ACTIVE_APPROVAL).read_text()
    )
    assert approval["pin"]["repository"] in {
        "https://github.com/tmlr-group/AlphaDiana.git",
        "https://github.com/tmlr-group/AlphaDiana.git",
    }
    commit = approval["pin"]["commit"]
    assert commit == approval["anchor"]["commit"]
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert requirement.url == f"git+{approval['pin']['repository']}@{commit}"


def test_apollo_release_is_explicitly_optional():
    requirement = selected("alphaapollo", "apollo")
    source(requirement, "AlphaApollo")
    assert requirement.marker is not None
    assert not requirement.marker.evaluate({"extra": ""})
    assert not requirement.marker.evaluate({"extra": "diana"})

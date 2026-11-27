"""Consumer ownership contract; mechanism tests live in AlphaCore."""

from alphacore.containers import DockerPythonRunner as CoreRunner

from alphahebe.integrations.diana.runtime.container_program import (
    OWNERSHIP,
    ContainerProgramConfig,
    DockerPythonRunner,
)


def test_hebe_runner_preserves_persisted_owner_and_identity_contract(monkeypatch):
    monkeypatch.setattr("alphacore.containers.shutil.which", lambda _: "/trusted/docker")
    runner = DockerPythonRunner(ContainerProgramConfig("sha256:" + "a" * 64))
    assert isinstance(runner, CoreRunner)
    assert runner.identity["schema"] == "alphahebe.container-python.v1"
    assert runner.ownership is OWNERSHIP
    owner = "hebe-eval-" + "c" * 32
    command = runner.create_command("hebe-program-" + "d" * 32, owner)
    assert "org.alphahebe.container-owner=" + owner in command

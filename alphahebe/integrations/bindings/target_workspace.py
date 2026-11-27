"""Explicit source exposure for an optimizer and its isolated target runtime.

Paths are exact, revision-pinned files, not host filesystem permissions. Runtime
isolation remains the runner's responsibility. Unlisted files never enter the
candidate artifact or optimizer context.
"""

from collections.abc import Callable
from dataclasses import dataclass

from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter


@dataclass(frozen=True)
class TargetWorkspace:
    revision: str
    mutable: tuple[str, ...]
    read_only: tuple[str, ...]
    entrypoint: str
    function: str = "run"
    candidate_validator: Callable[[SourceTree], None] | None = None

    def __post_init__(self):
        for group in (self.mutable, self.read_only):
            if not isinstance(group, tuple) or len(set(group)) != len(group):
                raise ValueError("Workspace paths must be unique tuples")
        if set(self.mutable) & set(self.read_only):
            raise ValueError("Mutable and read-only paths must be disjoint")
        # Reuse the established traversal, protected-path and secret checks for
        # both exposure classes; read-only is not permission to expose secrets.
        for paths in (self.mutable, self.mutable + self.read_only):
            SourceWorkspaceMaterializer(
                self.revision,
                SourceMutationPolicy(
                    frozenset(SourceSelector(path, "replace_file") for path in paths)
                ),
            )
        if self.entrypoint not in self.mutable + self.read_only:
            raise ValueError("Entrypoint must be explicitly exposed")
        if not self.entrypoint.endswith(".py") or not self.function.isidentifier():
            raise ValueError("Python workspace requires a Python entrypoint and function")
        if self.candidate_validator is not None and not callable(self.candidate_validator):
            raise TypeError("candidate_validator must be callable")

    def materializer(self):
        return SourceWorkspaceMaterializer(
            self.revision,
            SourceMutationPolicy(
                frozenset(SourceSelector(path, "replace_file") for path in self.mutable)
            ),
        )

    def snapshot(self, tree: SourceTree) -> SourceTree:
        if tree.revision != self.revision:
            raise ValueError("Workspace revision mismatch")
        paths = self.mutable + self.read_only
        missing = set(paths) - set(tree.files)
        if missing:
            raise ValueError(f"Declared workspace files are missing: {sorted(missing)}")
        selected = SourceTree(
            tree.revision,
            {path: tree.files[path] for path in paths},
            {path: tree.modes[path] for path in paths},
        )
        self.materializer().validate(selected)
        # Reject binary optimizer inputs before the first paid model call.
        for content in selected.files.values():
            content.decode("utf-8")
        if self.candidate_validator is not None:
            self.candidate_validator(selected)
        return selected

    def context(self, tree: SourceTree) -> dict[str, str]:
        tree = self.snapshot(tree)
        return {path: tree.files[path].decode("utf-8") for path in self.read_only}

    def adapter(self) -> SourceFileAdapter:
        return SourceFileAdapter(self.materializer(), self.candidate_validator)

    def execute(self, runner, tree: SourceTree, *, public_input, owner=None):
        tree = self.snapshot(tree)
        return runner.run(
            {
                path: content.decode("utf-8")
                for path, content in tree.files.items()
                if path.endswith(".py")
            },
            entrypoint=self.entrypoint,
            function=self.function,
            public_input=public_input,
            owner=owner,
        )

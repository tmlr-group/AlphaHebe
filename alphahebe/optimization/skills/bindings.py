"""Compile phase guidance against existing executable policy, without effects."""

from dataclasses import asdict, dataclass

from alphahebe._internal.json_file import digest
from alphahebe.optimization.skills import load_skill
from alphahebe.optimization.skills.catalog import strategy_skill


@dataclass(frozen=True)
class SkillBindings:
    diagnosis: str
    mutation: str
    parent_selection: str
    task_selection: str
    admission: str
    continuation: str
    acceptance: str
    artifact_kind: str
    max_sessions: int

    @property
    def identity(self):
        ids = (
            "lifecycle",
            *(
                getattr(self, field)
                for field in (
                    "diagnosis",
                    "mutation",
                    "parent_selection",
                    "task_selection",
                    "admission",
                    "continuation",
                    "acceptance",
                )
            ),
        )
        return {
            "schema": "alphahebe.phase-skills.v1",
            **asdict(self),
            "skills": [
                {"id": id, "sha256": load_skill(id).sha256, "contract": asdict(strategy_skill(id))}
                for id in ids
            ],
        }

    @property
    def digest(self):
        return digest(self.identity)

    def skills_for(self, phase):
        names = {
            "parent_selection": (self.parent_selection, self.task_selection),
            "diagnosis": (self.diagnosis,),
            "mutation": (self.mutation,),
            "acceptance": (self.acceptance, self.admission, self.continuation),
        }[phase]
        return (load_skill("lifecycle"), *(load_skill(name) for name in names))


def compile_bindings(value, *, features, revisions, artifact_kind, ordered=True):
    """No implicit aliases, multi-choice fallback or unsupported native loop wrapping."""
    if not isinstance(value, dict) or set(value) != {
        "schema",
        "diagnosis",
        "mutation",
        "search",
        "acceptance",
        "max_sessions",
    }:
        raise ValueError(
            "skill_bindings requires schema, diagnosis, mutation, search, acceptance, max_sessions"
        )
    if value["schema"] != "alphahebe.phase-skills.v1":
        raise ValueError("Unsupported skill_bindings schema")
    if not ordered or len(features.options) != 1:
        raise ValueError("Phase skills currently require ordered search and one frozen strategy")
    if type(value["max_sessions"]) is not int or value["max_sessions"] < 1:
        raise ValueError("skill_bindings.max_sessions must be a positive integer")
    slots = {"parent_selection", "task_selection", "admission", "continuation"}
    if not isinstance(value["search"], dict) or set(value["search"]) != slots:
        raise ValueError("skill_bindings.search requires four separate decision slots")
    chosen = {key: value[key] for key in ("diagnosis", "mutation", "acceptance")}
    chosen.update(value["search"])
    for key, id in chosen.items():
        declaration = strategy_skill(id)
        phase, slot = ("search", key) if key in slots else (key, None)
        if declaration.phase != phase or declaration.slot != slot:
            raise ValueError(f"Skill {id!r} cannot bind {key}")
        if artifact_kind not in declaration.artifact_kinds:
            raise ValueError(f"Skill {id!r} does not support {artifact_kind}")
    if chosen["diagnosis"] == "diagnosis/dependency-feedback":
        raise ValueError(
            "Dependency feedback requires a real TextGrad graph step, not a workflow critic"
        )
    policy = features.options[0]
    required = {
        "parent_selection": "search/parent-selection/"
        + {"coverage": "example-coverage", "agent": "archive-guided"}[
            policy.search.parent_selection
        ],
        "task_selection": "search/task-selection/"
        + {"epoch-shuffled": "epoch-shuffle", "seeded-shuffle": "seeded-shuffle"}.get(
            policy.search.batch_sampling, "unsupported"
        ),
        "admission": "search/admission/"
        + {"strict-improvement": "strict-improvement", "exploration": "measured-exploration"}[
            policy.search.admission
        ],
        "continuation": "search/continuation/" + revisions.strategy,
        "acceptance": "acceptance/"
        + ("repair-preservation" if features.acceptance.output_checks else "paired-quality"),
    }
    for key, expected in required.items():
        if chosen[key] != expected:
            raise ValueError(
                f"Skill binding {key} conflicts with executable policy; expected {expected}"
            )
    return SkillBindings(**chosen, artifact_kind=artifact_kind, max_sessions=value["max_sessions"])

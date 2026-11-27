"""Lifecycle owners are real implementations, without speculative search packages."""

from pathlib import Path

import alphahebe
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLM
from alphahebe.optimization.lifecycle.contracts.prompt import MessageLLM as PromptMessageLLM


def test_lifecycle_owners_exist_and_unused_search_reservations_are_retired() -> None:
    root = Path(alphahebe.__file__).parent
    lifecycle = root / "optimization" / "lifecycle"
    for name in ("controller.py", "budget.py", "feedback.py", "continuation.py"):
        assert (lifecycle / name).is_file()
    for name in ("contracts", "proposal", "evaluation", "selection"):
        assert any(path.name != "__init__.py" for path in (lifecycle / name).glob("*.py"))
    assert not (root / "optimization" / "search").exists()
    readme = root / "artifacts" / "tool" / "README.md"
    assert "Add Python" in readme.read_text()
    assert list(readme.parent.glob("*.py")) == []


def test_prompt_sampling_reexports_the_shared_message_contract() -> None:
    assert PromptMessageLLM is MessageLLM

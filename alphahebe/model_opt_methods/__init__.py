"""Model-weight optimization semantics and method-specific data contracts."""


def resolve_model_method(name: str, *, artifact_kind: str, media_type: str) -> type:
    """Resolve a model method after checking its input, without loading a trainer."""
    if name != "self_hpo":
        raise ValueError(f"unknown model method {name!r}")
    if artifact_kind != "model":
        raise ValueError(f"model method does not support artifact kind {artifact_kind!r}")
    if media_type != "application/json":
        raise ValueError(f"model method does not support media type {media_type!r}")

    from alphahebe.model_opt_methods.self_hpo import SelfHPOOptimizer

    return SelfHPOOptimizer


__all__ = ["resolve_model_method"]

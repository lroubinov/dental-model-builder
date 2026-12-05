"""Dental Model Builder public API."""

__all__ = ["DentalModelPipeline", "ModelSettings", "PipelineResult"]
__version__ = "1.0.1"


def __getattr__(name):
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


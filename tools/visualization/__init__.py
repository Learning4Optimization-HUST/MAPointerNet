"""Visualization helpers retained for optional route plotting."""

__all__ = ["GraphPlot"]


def __getattr__(name: str):
    if name == "GraphPlot":
        from .graph_plot import GraphPlot

        return GraphPlot
    raise AttributeError(f"module 'tools.visualization' has no attribute {name!r}")

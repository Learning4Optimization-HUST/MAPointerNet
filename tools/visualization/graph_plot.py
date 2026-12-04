import os
import time
import warnings
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import MatplotlibDeprecationWarning

warnings.simplefilter("ignore", MatplotlibDeprecationWarning)


def _normalize_graph_input(graph: np.ndarray) -> np.ndarray:
    if graph.shape[-1] != 2:
        raise ValueError("graph must be 2D coordinates")
    if graph.ndim == 3 and graph.shape[0] == 1:
        graph = graph.squeeze(0)
    if graph.ndim != 2:
        raise ValueError("graph must be a single [N, 2] array")
    return graph


def _route_points(graph: np.ndarray, route: List[int], one_based: bool) -> list[np.ndarray]:
    return [graph[idx - 1 if one_based else idx] for idx in route]


class GraphPlot:
    """Plot MTSP graphs and routes."""

    def __init__(self) -> None:
        self.cmap = plt.get_cmap("hsv")

    def draw_graph(self, graph: np.ndarray, draw: bool = True, title: str | None = None):
        """Draw a set of node coordinates."""
        graph = _normalize_graph_input(graph)

        fig, ax = plt.subplots(1, 1)
        ax.plot(graph[:, 0], graph[:, 1], "b.")
        self.plot_format(ax, title=title)
        if draw:
            fig.show()
        return fig

    def draw_route(
        self,
        graph: np.ndarray,
        route_index: List[List[int]],
        draw: bool = True,
        title: str | None = None,
        one_based: bool = False,
    ):
        """Draw routes over a graph.

        Args:
            graph: Node coordinates shaped [N, 2].
            route_index: List of routes, each a list of node indices.
            draw: Whether to show the plot.
            title: Optional plot title.
            one_based: Whether route indices are 1-based.
        """
        graph = _normalize_graph_input(graph)

        fig, ax = plt.subplots(1, 1)

        num_routes = len(route_index)
        routes = [_route_points(graph, route_index[i], one_based=one_based) for i in range(num_routes)]

        color_idx = 0
        for route in routes:
            if not route:
                continue
            color_idx += 1
            route_arr = np.array(route)
            ax.plot(
                route_arr[:, 0],
                route_arr[:, 1],
                "o-",
                color=self.cmap(1.0 * color_idx / num_routes),
            )

        self.plot_format(ax, title=title)
        if draw:
            fig.show()
        return fig

    def combine_figs(self, figs: Iterable[plt.Figure]):
        """Combine multiple figures into a grid layout."""
        figs = list(figs)
        row = int(np.sqrt(len(figs)))
        col = len(figs) // row + (1 if len(figs) % row else 0)

        fig_combined, axs = plt.subplots(row, col, figsize=(5 * col, 5 * row))

        if isinstance(axs, np.ndarray):
            axs = axs.flatten().tolist()
        elif not isinstance(axs, list):
            axs = [axs]

        for source_fig, target_ax in zip(figs, axs):
            source_ax = source_fig.axes[0]

            for line in source_ax.get_lines():
                target_ax.plot(
                    line.get_xdata(),
                    line.get_ydata(),
                    color=line.get_color(),
                    linestyle=line.get_linestyle(),
                    marker=line.get_marker(),
                    markersize=line.get_markersize(),
                    label=line.get_label(),
                )

            for collection in source_ax.collections:
                if isinstance(collection, plt.matplotlib.collections.PathCollection):
                    offsets = collection.get_offsets()
                    if len(offsets) > 0:
                        x = offsets[:, 0]
                        y = offsets[:, 1]
                        sizes = collection.get_sizes()
                        colors = collection.get_facecolors()
                        size = sizes[0] if len(sizes) == 1 else sizes
                        color = colors[0] if len(colors) == 1 else colors
                        target_ax.scatter(x, y, s=size, c=color)

            target_ax.set_title(source_ax.get_title())

        for j in range(len(figs), len(axs)):
            axs[j].axis("off")

        fig_combined.tight_layout()

        for fig in figs:
            plt.close(fig)

        return fig_combined

    @staticmethod
    def plot_format(ax, title: str | None = None) -> None:
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xticks([])
        ax.set_yticks([])
        if title is not None:
            ax.set_title(title)

    @staticmethod
    def save_svg(fig, output_dir: str | None = None, index: int | None = None, kind: str = "route") -> bool:
        if fig is None:
            print("fig is None")
            return False

        if kind not in {"route", "graph"}:
            print("save fig type error")
            return False

        file_dir = output_dir if output_dir is not None else "./graph"
        os.makedirs(file_dir, exist_ok=True)

        local_time = time.localtime()
        time_str = time.strftime("%y-%m-%d_%H:%M:%S", local_time)

        fig.savefig(f"{file_dir}/{index}_{kind}_{time_str}.svg")

        return True

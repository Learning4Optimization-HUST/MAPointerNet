from __future__ import annotations

import numpy as np
import torch


def _resolve_optional(value, default):
    return default if value is None else value


class GraphGenerator:
    """Generate random 2D graphs and augmentation variants."""

    def __init__(self, batch_size: int = 2, num: int = 5, dim: int = 2, seed: int | None = None) -> None:
        self.dim = dim
        self.batch_size = batch_size
        self.num = num
        self.last_data: np.ndarray | torch.Tensor | None = None
        self.last_distance_matrix: np.ndarray | torch.Tensor | None = None
        self.seed = seed
        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

    def _resolve_shape(
        self,
        batch_size: int | None = None,
        num: int | None = None,
        dim: int | None = None,
    ) -> tuple[int, int, int]:
        batch = _resolve_optional(batch_size, self.batch_size)
        nodes = _resolve_optional(num, self.num)
        dims = _resolve_optional(dim, self.dim)
        return batch, nodes, dims

    @staticmethod
    def _default_tensor_device() -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def generate(
        self,
        batch_size: int | None = None,
        num: int | None = None,
        dim: int | None = None,
        return_tensors: bool = False,
        device: torch.device | str | None = None,
    ) -> np.ndarray | torch.Tensor:
        batch, nodes, dims = self._resolve_shape(batch_size=batch_size, num=num, dim=dim)

        if return_tensors:
            if device is None:
                device = self._default_tensor_device()
            self.last_data = torch.rand(
                (batch, nodes, dims), device=device, dtype=torch.float32
            )
        else:
            self.last_data = np.random.rand(batch, nodes, dims).astype(np.float32)
        self.last_distance_matrix = None
        return self.last_data

    def generate_distance_matrix(
        self, batch_size: int | None = None, num: int | None = None, dim: int | None = None
    ) -> np.ndarray:
        data = self.generate(batch_size, num, dim)
        self.last_distance_matrix = self.nodes_to_matrix(data)
        return self.last_distance_matrix

    @staticmethod
    def nodes_to_matrix(nodes: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean distance matrices for batched nodes."""
        coords_expanded_1 = np.expand_dims(nodes, axis=2)
        coords_expanded_2 = np.expand_dims(nodes, axis=1)
        distance_matrix = np.sqrt(
            np.sum((coords_expanded_1 - coords_expanded_2) ** 2, axis=-1)
        )
        return distance_matrix

    @staticmethod
    def _augmentation_variants_numpy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
        return (
            np.concatenate((x, y), axis=2),
            np.concatenate((1 - x, y), axis=2),
            np.concatenate((x, 1 - y), axis=2),
            np.concatenate((1 - x, 1 - y), axis=2),
            np.concatenate((y, x), axis=2),
            np.concatenate((1 - y, x), axis=2),
            np.concatenate((y, 1 - x), axis=2),
            np.concatenate((1 - y, 1 - x), axis=2),
        )

    @staticmethod
    def augment_xy_data_by_8_fold_numpy(batch_graph: np.ndarray) -> np.ndarray:
        """Apply 8-fold symmetry augmentation to a numpy batch."""
        x = batch_graph[:, :, [0]]
        y = batch_graph[:, :, [1]]

        variants = GraphGenerator._augmentation_variants_numpy(x, y)

        return np.stack(
            variants, axis=1
        ).reshape(-1, *batch_graph.shape[1:])

    @staticmethod
    def _augmentation_variants_torch(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            torch.cat((x, y), dim=2),
            torch.cat((1 - x, y), dim=2),
            torch.cat((x, 1 - y), dim=2),
            torch.cat((1 - x, 1 - y), dim=2),
            torch.cat((y, x), dim=2),
            torch.cat((1 - y, x), dim=2),
            torch.cat((y, 1 - x), dim=2),
            torch.cat((1 - y, 1 - x), dim=2),
        )

    @staticmethod
    def augment_xy_data_by_8_fold(batch_graph: torch.Tensor) -> torch.Tensor:
        """Apply 8-fold symmetry augmentation to a torch batch."""
        x = batch_graph[:, :, [0]]
        y = batch_graph[:, :, [1]]

        variants = GraphGenerator._augmentation_variants_torch(x, y)

        return torch.stack(
            variants, dim=1
        ).reshape(-1, *batch_graph.shape[1:])

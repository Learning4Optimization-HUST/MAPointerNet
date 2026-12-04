import math


class ParamCosineScheduler:
    """Cosine decay scheduler for scalar parameters."""

    def __init__(self, init_value: float, min_value: float, n_epoch: int) -> None:
        self.init_value = init_value
        self.min_value = min_value
        self.n_epoch = n_epoch

    def _decay_span(self) -> float:
        return self.init_value - self.min_value

    def _value_from_progress(self, progress: float) -> float:
        span = self._decay_span()
        cosine = math.cos(math.pi * progress)
        return self.min_value + 0.5 * span * (1 + cosine)

    def _is_finished(self, cur_epoch: int) -> bool:
        return cur_epoch >= self.n_epoch

    def _progress(self, cur_epoch: int) -> float:
        return cur_epoch / self.n_epoch

    def get_value(self, cur_epoch: int) -> float:
        """Compute min + 0.5 * (init - min) * (1 + cos(cur * pi / n))."""
        if self._is_finished(cur_epoch):
            return self.min_value

        progress = self._progress(cur_epoch)
        return self._value_from_progress(progress)

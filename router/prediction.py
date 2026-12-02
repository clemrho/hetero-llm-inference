"""Small history-only predictors used by the workflow controller."""
from dataclasses import dataclass
import math


@dataclass
class GapHistory:
    count: int = 0
    mean: float = 0.0
    variance: float = 0.0

    def observe(self, value, alpha=0.25):
        if self.count == 0:
            self.mean, self.variance = value, 0.0
        else:
            delta = value - self.mean
            self.mean += alpha * delta
            self.variance = (1 - alpha) * (self.variance + alpha * delta * delta)
        self.count += 1

    def predict(self, fallback, uncertainty=1.0):
        if self.count == 0:
            return fallback
        # A conservative heuristic, not a statistical confidence guarantee.
        return max(0.0, self.mean - uncertainty * math.sqrt(self.variance))

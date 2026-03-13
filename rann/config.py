from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class RANNConfig:
    k: int = 15
    T: int = 10
    metric: str = "euclidean"
    supercharge: bool = True
    M1: int = 5
    M2: int = 5
    seed: int = 42
    dtype: type = np.float32


@dataclass
class ExperimentConfig:
    real_data: Optional[str] = None
    npz_key: str = "embeddings"
    N: int = 122_880
    d: int = 768
    k: int = 15
    T: int = 10
    metric: str = "euclidean"
    supercharge: bool = True
    M1: int = 5
    M2: int = 5
    seed: int = 42
    n_probes: int = 2000
    exact_batch_size: int = 256

    def to_rann(self):
        return RANNConfig(k=self.k, T=self.T, metric=self.metric,
                          supercharge=self.supercharge, M1=self.M1,
                          M2=self.M2, seed=self.seed)


@dataclass
class BenchmarkConfig:
    real_data: Optional[str] = None
    npz_key: str = "embeddings"
    N: int = 20_000
    d: int = 768
    k: int = 15
    T: int = 10
    n_queries: int = 500
    seed: int = 0


@dataclass
class PlotExperimentConfig:
    L: int = 10
    k_values: List[int] = field(default_factory=lambda: [15])
    d_values: List[int] = field(default_factory=lambda: [15, 30, 50, 100, 200])
    n_trials: int = 5
    seed: int = 42
    d_table: List[int] = field(default_factory=lambda: [15, 50, 100, 200])
    k_table: List[int] = field(default_factory=lambda: [15, 30, 60])

    @property
    def N(self):
        return 30 * (2 ** self.L)


def load_data(path, key="embeddings"):
    data = np.load(path, allow_pickle=False)
    if hasattr(data, 'files'):
        X = data[key].astype(np.float32)
    else:
        X = np.asarray(data).astype(np.float32)
    return X

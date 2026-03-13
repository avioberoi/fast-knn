import numpy as np

def adapt_euclidean(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)).astype(np.float32)

def adapt_cosine(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return (X / norms).astype(np.float32)

def adapt_mahalanobis(X: np.ndarray) -> np.ndarray:
    from sklearn.covariance import LedoitWolf

    X64 = X.astype(np.float64)
    X64 -= X64.mean(axis=0)
    cov = LedoitWolf().fit(X64).covariance_
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-10)  # floor small eigenvalues
    W = eigvecs * (1.0 / np.sqrt(eigvals))[None, :]  # whitening: W = V diag(1/sqrt(λ))
    return (X64 @ W).astype(np.float32)

ADAPTERS = {
    "euclidean": adapt_euclidean,
    "cosine": adapt_cosine,
    "mahalanobis": adapt_mahalanobis,
}

def get_adapter(metric: str):
    return ADAPTERS[metric]
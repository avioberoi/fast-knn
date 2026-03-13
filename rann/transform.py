import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _givens_sweep(X, cos_a, sin_a, d):
    N = X.shape[0]
    for k in range(d - 1):
        c, s = cos_a[k], sin_a[k]
        for i in prange(N):
            xk  = X[i, k]
            xk1 = X[i, k + 1]
            X[i, k]     =  c * xk + s * xk1
            X[i, k + 1] = -s * xk + c * xk1


class PseudoRandomTransform:
    def __init__(self, d, M1=5, M2=5, rng=None):
        self.d = d
        self.M1, self.M2 = M1, M2
        M = M1 + M2
        rng = rng or np.random.default_rng()
        self.perms = [rng.permutation(d).astype(np.int32) for _ in range(M)]
        angles = [rng.uniform(0, 2*np.pi, d-1).astype(np.float32) for _ in range(M)]
        self.cos_a = [np.cos(a) for a in angles]
        self.sin_a = [np.sin(a) for a in angles]

    def _apply_fft_block(self, X):
        d = self.d
        d_even = d - (d % 2)
        Z = X[:, :d_even:2] + 1j * X[:, 1:d_even:2]
        TZ = np.fft.fft(Z, axis=1, norm="ortho")
        out = np.empty_like(X)
        out[:, :d_even:2] = TZ.real
        out[:, 1:d_even:2] = TZ.imag
        if d % 2 == 1:
            out[:, -1] = X[:, -1]
        return out

    def apply(self, X):
        X = X.copy().astype(np.float32)
        # Right group: stages M1..M1+M2-1 (applied first per Eq. 3)
        for j in range(self.M1, self.M1 + self.M2):
            X = X[:, self.perms[j]]
            _givens_sweep(X, self.cos_a[j], self.sin_a[j], self.d)
        X = self._apply_fft_block(X).astype(np.float32)
        # Left group: stages 0..M1-1
        for j in range(self.M1):
            X = X[:, self.perms[j]]
            _givens_sweep(X, self.cos_a[j], self.sin_a[j], self.d)
        return X

    def apply_single(self, y):
        return self.apply(y.reshape(1, -1)).ravel()


class DenseOrthogonal:
    """Fast alternative: Haar-random orthogonal via QR. One BLAS GEMM"""
    def __init__(self, d, rng=None):
        rng = rng or np.random.default_rng()
        G = rng.standard_normal((d, d)).astype(np.float64)
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))[None, :]
        self.Q = Q.astype(np.float32)

    def apply(self, X):
        return X @ self.Q

    def apply_single(self, y):
        return y @ self.Q
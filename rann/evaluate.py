import numpy as np

def exact_knn(X, k, probes=None, batch_size=256):
    """Brute-force k-NN for probe points against all N points in X"""
    N = X.shape[0]
    if probes is None:
        probes = np.arange(min(2000, N))
    sq = np.einsum("ij,ij->i", X, X)
    n = len(probes)
    ids = np.empty((n, k), dtype=np.int32)
    dists = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        p = probes[s:e]
        D = sq[p, None] + sq[None, :] - 2.0 * (X[p] @ X.T)
        np.maximum(D, 0.0, out=D)
        for i, pi in enumerate(p):
            D[i, pi] = np.inf
        top = np.argpartition(D, k, axis=1)[:, :k]
        top_d = np.take_along_axis(D, top, axis=1)
        order = np.argsort(top_d, axis=1)
        ids[s:e] = np.take_along_axis(top, order, axis=1)
        dists[s:e] = np.take_along_axis(top_d, order, axis=1)
    return ids, dists


def exact_knn_query(X_db, X_q, k, batch_size=256):
    """Brute-force k-NN: queries against separate database (batched to avoid OOM)"""
    sq_db = np.einsum("ij,ij->i", X_db, X_db)
    sq_q = np.einsum("ij,ij->i", X_q, X_q)
    M = X_q.shape[0]
    ids = np.empty((M, k), dtype=np.int32)
    dists = np.empty((M, k), dtype=np.float32)
    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        D = sq_q[s:e, None] + sq_db[None, :] - 2.0 * (X_q[s:e] @ X_db.T)
        np.maximum(D, 0.0, out=D)
        top = np.argpartition(D, k, axis=1)[:, :k]
        top_d = np.take_along_axis(D, top, axis=1)
        order = np.argsort(top_d, axis=1)
        ids[s:e] = np.take_along_axis(top, order, axis=1)
        dists[s:e] = np.take_along_axis(top_d, order, axis=1)
    return ids, dists


def recall_at_k(true_ids, pred_ids):
    """Fraction of true k-NN recovered"""
    n, k = true_ids.shape
    return sum(len(np.intersect1d(true_ids[i], pred_ids[i])) for i in range(n)) / (n * k)


def distance_ratio(true_dists, pred_dists):
    """Ratio of mean distances (susp / true)"""
    r = pred_dists.mean(axis=1) / np.maximum(true_dists.mean(axis=1), 1e-10)
    return float(r.mean())
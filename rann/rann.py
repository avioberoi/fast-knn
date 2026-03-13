import time
import numpy as np
from .config import RANNConfig
from .transform import PseudoRandomTransform, DenseOrthogonal
from .tree import build_tree, compute_depth, find_leaves, gather_candidates
from .search import leaf_local_search
from .merge import merge_suspects, dedup_topk
from .supercharging import supercharge


class RANN:
    def __init__(self, cfg=None):
        self.cfg = cfg or RANNConfig()
        self.transforms = []
        self.trees = []

    def _adapt(self, X):
        m = self.cfg.metric
        if m == "euclidean":
            self._mean = X.mean(axis=0)
            return (X - self._mean).astype(np.float32)
        elif m == "cosine":
            norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-10)
            return (X / norms).astype(np.float32)
        elif m == "mahalanobis":
            from sklearn.covariance import LedoitWolf
            X64 = X.astype(np.float64)
            self._mean = X64.mean(axis=0)
            X64 -= self._mean
            cov = LedoitWolf().fit(X64).covariance_
            evals, evecs = np.linalg.eigh(cov)
            evals = np.maximum(evals, 1e-10)
            self._whiten = (evecs / np.sqrt(evals)[None, :]).astype(np.float32)
            return (X64 @ self._whiten).astype(np.float32)

    def _adapt_query(self, Y):
        m = self.cfg.metric
        if m == "euclidean":
            return (Y - self._mean).astype(np.float32)
        elif m == "cosine":
            norms = np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-10)
            return (Y / norms).astype(np.float32)
        elif m == "mahalanobis":
            return ((Y.astype(np.float64) - self._mean) @ self._whiten).astype(np.float32)

    def fit(self, X):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        timings = {}

        t0 = time.time()
        X_base = self._adapt(X)
        N, d = X_base.shape
        k = cfg.k
        L = compute_depth(N, k)
        sq = np.einsum("ij,ij->i", X_base, X_base)
        timings["adapt"] = time.time() - t0
        print(f"[RANN] N={N} d={d} k={k} T={cfg.T} L={L} metric={cfg.metric}")

        sus_ids = np.full((N, k), -1, dtype=np.int32)
        sus_dists = np.full((N, k), np.inf, dtype=np.float32)
        self.transforms, self.trees = [], []

        for t in range(cfg.T):
            ti = time.time()

            # Step 2: fresh random rotation
            rot = PseudoRandomTransform(d, cfg.M1, cfg.M2, rng=rng)
            self.transforms.append(rot)

            # Step 3: build tree on first L rotated coordinates
            t1 = time.time()
            X_rot = rot.apply(X_base)
            t_rot = time.time() - t1
            tree = build_tree(X_rot[:, :L], k)
            self.trees.append(tree)
            del X_rot  # distances computed in base metric space, not rotated

            # Steps 4-5: leaf-centric local search
            t1 = time.time()
            new_ids, new_dists = leaf_local_search(X_base, sq, tree, k)
            t_search = time.time() - t1

            # Step 6: merge
            t1 = time.time()
            sus_ids, sus_dists = merge_suspects(sus_ids, sus_dists, new_ids, new_dists, k)
            t_merge = time.time() - t1

            elapsed = time.time() - ti
            timings[f"iter_{t+1}"] = elapsed
            print(f"  iter {t+1}/{cfg.T}: rot={t_rot:.2f}s search={t_search:.2f}s "
                  f"merge={t_merge:.2f}s total={elapsed:.2f}s")

        # Step 7: supercharging
        if cfg.supercharge:
            t1 = time.time()
            sus_ids, sus_dists = supercharge(X_base, sq, sus_ids, sus_dists, k)
            timings["supercharge"] = time.time() - t1
            print(f"  supercharge: {timings['supercharge']:.2f}s")

        timings["total"] = time.time() - t0
        print(f"  total: {timings['total']:.2f}s")

        self.X_base, self.sq = X_base, sq
        self.suspect_ids, self.suspect_dists = sus_ids, sus_dists
        self.timings = timings
        return {"suspect_ids": sus_ids, "suspect_dists": sus_dists, "timings": timings}

    def query(self, Y):
        cfg = self.cfg
        k = cfg.k
        X, sq = self.X_base, self.sq

        Y_base = self._adapt_query(Y.reshape(-1, X.shape[1]))
        M = Y_base.shape[0]
        sq_q = np.einsum("ij,ij->i", Y_base, Y_base)

        q_ids = np.full((M, k), -1, dtype=np.int32)
        q_dists = np.full((M, k), np.inf, dtype=np.float32)

        for rot, tree in zip(self.transforms, self.trees):
            L = tree["L"]
            # transform query, route through tree
            Y_rot = rot.apply(Y_base)
            labels = find_leaves(Y_rot[:, :L], tree)

            iter_ids = np.full((M, k), -1, dtype=np.int32)
            iter_dists = np.full((M, k), np.inf, dtype=np.float32)

            # Group queries by leaf for block GEMM
            for label in np.unique(labels):
                qi = np.where(labels == label)[0]
                cpts = gather_candidates(tree, int(label))
                if len(cpts) == 0:
                    continue
                D = sq_q[qi, None] + sq[cpts][None, :] - 2.0 * (Y_base[qi] @ X[cpts].T)
                np.maximum(D, 0.0, out=D)
                ak = min(k, len(cpts))
                top = np.argpartition(D, ak, axis=1)[:, :ak]
                top_d = np.take_along_axis(D, top, axis=1)
                order = np.argsort(top_d, axis=1)[:, :k]
                fk = min(k, ak)
                iter_ids[qi, :fk] = cpts[np.take_along_axis(top, order, axis=1)[:, :fk]]
                iter_dists[qi, :fk] = np.take_along_axis(top_d, order, axis=1)[:, :fk]

            # union across iterations
            q_ids, q_dists = merge_suspects(q_ids, q_dists, iter_ids, iter_dists, k)

        # Supercharge query via database suspect table
        if cfg.supercharge and self.suspect_ids is not None:
            q_ids, q_dists = self._supercharge_query(Y_base, sq_q, q_ids, q_dists)

        return q_ids, q_dists

    def _supercharge_query(self, Y_base, sq_q, q_ids, q_dists):
        k = self.cfg.k
        X, sq, N = self.X_base, self.sq, self.X_base.shape[0]
        M = Y_base.shape[0]

        safe = np.clip(q_ids, 0, N - 1)
        sos = self.suspect_ids[safe.ravel()].reshape(M, k * k)

        flat = sos.ravel()
        uniq, inv = np.unique(flat, return_inverse=True)
        inv = inv.reshape(M, k * k)
        safe_u = np.clip(uniq, 0, N - 1)

        D = sq_q[:, None] + sq[safe_u][None, :] - 2.0 * (Y_base @ X[safe_u].T)
        np.maximum(D, 0.0, out=D)
        if (uniq < 0).any():
            D[:, uniq < 0] = np.inf

        sos_d = D[np.arange(M)[:, None], inv].astype(np.float32)
        sos_d[sos < 0] = np.inf

        all_ids = np.concatenate([q_ids, sos], axis=1)
        all_d = np.concatenate([q_dists, sos_d], axis=1)
        return dedup_topk(all_ids, all_d, k)
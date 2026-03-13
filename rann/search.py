import numpy as np
from .tree import contact1

def leaf_local_search(X_base, sq_norms, tree, k):
    N = X_base.shape[0]
    nl = tree["num_leaves"]
    L = tree["L"]
    idx = tree["indices"]
    ls, le = tree["leaf_starts"], tree["leaf_ends"]

    ids = np.full((N, k), -1, dtype=np.int32)
    dists = np.full((N, k), np.inf, dtype=np.float32)

    for j in range(nl):
        qs, qe = int(ls[j]), int(le[j])
        if qe <= qs:
            continue
        qpts = idx[qs:qe]

        # Candidate pool: self + contact-1 leaves
        cand = [idx[ls[j]:le[j]]]
        for cl in contact1(j, L):
            if 0 <= cl < nl:
                cs, ce = int(ls[cl]), int(le[cl])
                if ce > cs:
                    cand.append(idx[cs:ce])
        cpts = np.concatenate(cand)
        nc = len(cpts)

        D = sq_norms[qpts, None] + sq_norms[cpts][None, :] - 2.0 * (X_base[qpts] @ X_base[cpts].T)
        np.maximum(D, 0.0, out=D)
        D[qpts[:, None] == cpts[None, :]] = np.inf  # self-exclusion

        actual_k = min(k, nc - 1)
        if actual_k <= 0:
            continue
        top = np.argpartition(D, actual_k, axis=1)[:, :actual_k]
        top_d = np.take_along_axis(D, top, axis=1)
        order = np.argsort(top_d, axis=1)[:, :k]
        fk = min(k, actual_k)
        ids[qpts, :fk] = cpts[np.take_along_axis(top, order, axis=1)[:, :fk]]
        dists[qpts, :fk] = np.take_along_axis(top_d, order, axis=1)[:, :fk]

    return ids, dists
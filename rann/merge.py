import numpy as np

def dedup_topk(ids, dists, k):
    """
    Per-row dedup + top-k selection on (N, W) candidate arrays.
    Sorts by distance, marks duplicate IDs as inf, selects best k unique.
    """
    N, W = ids.shape
    order = np.argsort(dists, axis=1)
    s_ids = np.take_along_axis(ids, order, axis=1)
    s_dists = np.take_along_axis(dists, order, axis=1)

    if W <= 4 * k:
        # Column scan: O(N * W^2), fast for W ~ 2k
        for j in range(1, W):
            dup = (s_ids[:, :j] == s_ids[:, j:j+1]).any(axis=1)
            s_dists[dup, j] = np.inf
        s_dists[s_ids < 0] = np.inf
    else:
        # Row-wise set dedup: O(N * W), better for W = k + k^2
        for i in range(N):
            seen = set()
            for j in range(W):
                uid = int(s_ids[i, j])
                if uid < 0 or uid in seen:
                    s_dists[i, j] = np.inf
                else:
                    seen.add(uid)
                    if len(seen) >= k:
                        s_dists[i, j+1:] = np.inf
                        break

    ak = min(k, W)
    top = np.argpartition(s_dists, ak, axis=1)[:, :ak]
    o_ids = np.take_along_axis(s_ids, top, axis=1)
    o_dists = np.take_along_axis(s_dists, top, axis=1)
    final = np.argsort(o_dists, axis=1)[:, :k]
    return np.take_along_axis(o_ids, final, axis=1), np.take_along_axis(o_dists, final, axis=1)


def merge_suspects(old_ids, old_dists, new_ids, new_dists, k):
    return dedup_topk(
        np.concatenate([old_ids, new_ids], axis=1),
        np.concatenate([old_dists, new_dists], axis=1),
        k,
    )
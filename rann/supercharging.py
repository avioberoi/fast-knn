import numpy as np
from .merge import dedup_topk


def supercharge(X_base, sq_norms, suspect_ids, suspect_dists, k, batch_size=512):
    N = X_base.shape[0]
    safe = np.clip(suspect_ids, 0, N - 1)

    # (N, k*k): for each point, gather all suspects-of-suspects
    sos_ids = suspect_ids[safe.ravel()].reshape(N, k * k)

    out_ids = suspect_ids.copy()
    out_dists = suspect_dists.copy()

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        B = e - s
        batch_sos = sos_ids[s:e]

        # Deduplicate candidate IDs across batch for smaller GEMM
        flat = batch_sos.ravel()
        uniq, inv = np.unique(flat, return_inverse=True)
        inv = inv.reshape(B, k * k)
        safe_u = np.clip(uniq, 0, N - 1)

        # Block distances
        D = sq_norms[s:e, None] + sq_norms[safe_u][None, :] \
            - 2.0 * (X_base[s:e] @ X_base[safe_u].T)
        np.maximum(D, 0.0, out=D)
        if (uniq < 0).any():
            D[:, uniq < 0] = np.inf

        # Map back via fancy indexing
        sos_d = D[np.arange(B)[:, None], inv].astype(np.float32)
        sos_d[batch_sos < 0] = np.inf
        sos_d[batch_sos == np.arange(s, e)[:, None]] = np.inf

        # Merge with current suspects + dedup
        all_ids = np.concatenate([suspect_ids[s:e], batch_sos], axis=1)
        all_d = np.concatenate([suspect_dists[s:e], sos_d], axis=1)
        out_ids[s:e], out_dists[s:e] = dedup_topk(all_ids, all_d, k)

    return out_ids, out_dists
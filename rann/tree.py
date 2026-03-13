import numpy as np

def compute_depth(N, k):
    return int(np.floor(np.log2(N / k)))


def build_tree(X_rot, k):
    """
    Build tree from rotated coordinates (only first L columns used).
    """
    N = X_rot.shape[0]
    L = compute_depth(N, k)
    n_internal = 2**L - 1
    num_leaves = 2**L

    indices = np.arange(N, dtype=np.int32)
    thresholds = np.empty(n_internal, dtype=np.float32)
    split_coords = np.empty(n_internal, dtype=np.int32)

    level = [(0, N, 0)]
    for depth in range(L):
        coord = depth
        nxt = []
        for s, e, node in level:
            split_coords[node] = coord
            if e - s <= 1:
                thresholds[node] = -np.inf
                nxt += [(s, s, 2*node+1), (s, e, 2*node+2)]
                continue
            seg = indices[s:e]
            vals = X_rot[seg, coord]
            mid = (e - s) // 2
            part = np.argpartition(vals, mid)
            indices[s:e] = seg[part]
            thresholds[node] = vals[part[mid]]
            nxt += [(s, s+mid, 2*node+1), (s+mid, e, 2*node+2)]
        level = nxt

    leaf_starts = np.array([s for s,e,n in level], dtype=np.int32)
    leaf_ends   = np.array([e for s,e,n in level], dtype=np.int32)

    labels = np.empty(N, dtype=np.int32)
    for j in range(num_leaves):
        labels[indices[leaf_starts[j]:leaf_ends[j]]] = j

    return {
        "indices": indices, "leaf_starts": leaf_starts, "leaf_ends": leaf_ends,
        "labels": labels, "L": L, "num_leaves": num_leaves,
        "thresholds": thresholds, "split_coords": split_coords,
    }


def find_leaves(Y_rot, tree):
    L = tree["L"]
    n_internal = 2**L - 1
    M = Y_rot.shape[0]
    nodes = np.zeros(M, dtype=np.int32)
    for _ in range(L):
        coords = tree["split_coords"][nodes]
        vals = Y_rot[np.arange(M), coords]
        go_right = vals >= tree["thresholds"][nodes]
        nodes = np.where(go_right, 2*nodes+2, 2*nodes+1)
    return nodes - n_internal


def contact1(label, L):
    """Leaf labels at Hamming distance 1 from label"""
    return [label ^ (1 << b) for b in range(L)]


def gather_candidates(tree, label):
    """All point indices in contact-0 and contact-1 leaves"""
    L = tree["L"]
    nl = tree["num_leaves"]
    ls, le, idx = tree["leaf_starts"], tree["leaf_ends"], tree["indices"]
    parts = []
    for cl in [label] + contact1(label, L):
        if 0 <= cl < nl:
            s, e = int(ls[cl]), int(le[cl])
            if e > s:
                parts.append(idx[s:e])
    return np.concatenate(parts) if parts else np.array([], dtype=np.int32)
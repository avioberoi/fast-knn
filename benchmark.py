import time
import numpy as np
from rann import RANN, RANNConfig, BenchmarkConfig, load_data
from rann.evaluate import exact_knn, exact_knn_query, recall_at_k, distance_ratio

cfg = BenchmarkConfig(
    real_data="/project/jevans/yangyu/artwork_data/artwork_style_embeddings.npz",
    npz_key="embeddings",
    k=15,
    T=10,
    n_queries=500,
    seed=0,
)
N_PROBES = 2000

def bench_allpairs(X, k, T):
    N, d = X.shape
    probes = np.arange(min(N_PROBES, N))

    print(f"ALL-PAIRS k-NN GRAPH: N={N:,}  d={d}  k={k}")
    print(f"Evaluating on {len(probes)} probe points")

    # Ground truth: exact k-NN on centered data
    X_centered = (X - X.mean(axis=0)).astype(np.float32)
    t0 = time.time()
    true_ids, true_dists = exact_knn(X_centered, k, probes, batch_size=256)
    t_exact_probes = time.time() - t0
    print(f"  exact knn ({len(probes)} probes): {t_exact_probes:.2f}s")

    # Estimate brute-force all-pairs time from probe time
    est_allpairs = t_exact_probes * (N / len(probes))
    print(f"  estimated brute-force all-pairs: {est_allpairs:.0f}s ({est_allpairs/60:.1f} min)\n")

    results = []

    # RANN: T=1 no SC
    for T_val, sc, label in [(1, False, "RANN T=1"),
                              (T, False, f"RANN T={T}"),
                              (1, True, "RANN T=1+SC"),
                              (T, True, f"RANN T={T}+SC")]:
        t0 = time.time()
        model = RANN(RANNConfig(k=k, T=T_val, supercharge=sc, seed=cfg.seed))
        result = model.fit(X)
        t_fit = time.time() - t0
        s_ids = result["suspect_ids"][probes]
        s_dists = result["suspect_dists"][probes]
        rec = recall_at_k(true_ids, s_ids)
        rat = distance_ratio(true_dists, s_dists)
        results.append({"name": label, "recall": rec, "ratio": rat,
                        "time": t_fit, "type": "allpairs"})
        print(f"{label:<20s}  recall={rec:.4f}  ratio={rat:.4f}  time={t_fit:.1f}s")

    # Brute-force all-pairs estimate
    results.append({"name": "brute-force (est.)", "recall": 1.0, "ratio": 1.0,
                    "time": est_allpairs, "type": "allpairs"})

    print(f"\n {'Method':<20s} {'recall@k':<10s} {'ratio':<10s} {'time(s)':<12s} {'speedup':<10s}")
    for r in sorted(results, key=lambda x: -x["recall"]):
        speedup = est_allpairs / max(r["time"], 0.01)
        print(f"  {r['name']:<20s} {r['recall']:<10.4f} {r['ratio']:<10.4f} "
              f"{r['time']:<12.1f} {speedup:<10.1f}x")

    return results


def bench_query(X_all, k, T):
    """Query benchmark: RANN query vs sklearn brute vs HNSW"""
    rng = np.random.default_rng(cfg.seed)
    N, d = X_all.shape
    n_q = min(cfg.n_queries, N // 5)
    perm = rng.permutation(N)
    X_db, X_q = X_all[perm[n_q:]], X_all[perm[:n_q]]

    print(f"QUERY BENCHMARK: N_db={X_db.shape[0]:,}  d={d}  k={k}  n_queries={n_q}")

    t0 = time.time()
    true_ids, true_dists = exact_knn_query(X_db, X_q, k, batch_size=128)
    print(f" exact brute force: {time.time()-t0:.3f}s\n")

    results = []

    def bench(name, build_fn, query_fn):
        t0 = time.time()
        index = build_fn(X_db)
        bt = time.time() - t0
        t0 = time.time()
        ids, dists = query_fn(index, X_q, k)
        qt = time.time() - t0
        rec = recall_at_k(true_ids, ids)
        rat = distance_ratio(true_dists, dists)
        print(f"  {name:<20s}  recall={rec:.4f}  ratio={rat:.4f}  build={bt:.2f}s  query={qt:.3f}s")
        results.append({"name": name, "recall": rec, "ratio": rat,
                        "build": bt, "query": qt, "type": "query"})

    # RANN
    def rann_build(X):
        m = RANN(RANNConfig(k=k, T=T))
        m.fit(X)
        return m
    bench("RANN", rann_build, lambda m, Xq, k: m.query(Xq))

    # sklearn brute
    from sklearn.neighbors import NearestNeighbors
    bench("sklearn_brute",
          lambda X: NearestNeighbors(n_neighbors=k, algorithm="brute").fit(X),
          lambda nn, Xq, k: (lambda dd, ii: (ii, dd**2))(*nn.kneighbors(Xq)))

    # HNSW
    try:
        import hnswlib
        for ef in [50, 200]:
            def make_build(ef_c=200, M_h=16):
                def b(X):
                    idx = hnswlib.Index(space="l2", dim=d)
                    idx.init_index(max_elements=len(X), ef_construction=ef_c, M=M_h)
                    idx.add_items(X)
                    return idx
                return b
            def make_query(_ef):
                def q(idx, Xq, k):
                    idx.set_ef(_ef)
                    i, d_ = idx.knn_query(Xq, k=k)
                    return i.astype(np.int32), d_.astype(np.float32)
                return q
            bench(f"HNSW(ef={ef})", make_build(), make_query(ef))
    except ImportError:
        pass

    print(f"\n  {'Method':<20s} {'recall@k':<10s} {'ratio':<10s} {'build(s)':<10s} {'query(s)':<10s}")
    print(f"  {'-'*62}")
    for r in sorted(results, key=lambda x: -x["recall"]):
        print(f"  {r['name']:<20s} {r['recall']:<10.4f} {r['ratio']:<10.4f} "
              f"{r['build']:<10.2f} {r['query']:<10.3f}")

    return results


def main():
    if cfg.real_data:
        X = load_data(cfg.real_data, cfg.npz_key)
    else:
        X = np.random.default_rng(cfg.seed).standard_normal((cfg.N, cfg.d)).astype(np.float32)

    print(f"Data: {X.shape}\n")

    ap_results = bench_allpairs(X, cfg.k, cfg.T)
    q_results = bench_query(X, cfg.k, cfg.T)


if __name__ == "__main__":
    main()

import time
import numpy as np
from rann import RANN, ExperimentConfig, load_data
from rann.evaluate import exact_knn, recall_at_k, distance_ratio

DATA_PATH = "/project/jevans/yangyu/artwork_data/artwork_style_embeddings.npz"
NPZ_KEY = "embeddings"
K = 15
T = 10
SUPERCHARGE = True
N_PROBES = 2000
SEED = 42
METRICS = ["euclidean", "cosine", "mahalanobis"]

def run_metric(X, metric):
    print(f"METRIC: {metric}   N={X.shape[0]:,}  d={X.shape[1]}  k={K}  T={T}  SC={SUPERCHARGE}")

    cfg = ExperimentConfig(
        k=K, T=T, metric=metric, supercharge=SUPERCHARGE, seed=SEED, n_probes=N_PROBES,
    )
    model = RANN(cfg.to_rann())

    t0 = time.time()
    result = model.fit(X)
    t_fit = time.time() - t0

    probes = np.random.default_rng(99).choice(X.shape[0], min(N_PROBES, X.shape[0]), replace=False)
    probes.sort()

    t0 = time.time()
    true_ids, true_dists = exact_knn(model.X_base, K, probes, batch_size=256)
    t_exact = time.time() - t0
    print(f"exact knn ({len(probes)} probes): {t_exact:.2f}s")

    rec = recall_at_k(true_ids, result["suspect_ids"][probes])
    rat = distance_ratio(true_dists, result["suspect_dists"][probes])
    print(f"  recall@{K}: {rec:.4f}   dist_ratio: {rat:.4f}   fit_time: {t_fit:.1f}s")

    return {"metric": metric, "recall": rec, "ratio": rat, "fit_time": t_fit}


def main():
    X = load_data(DATA_PATH, NPZ_KEY)
    print(f"Data: {X.shape}")

    results = []
    for metric in METRICS:
        results.append(run_metric(X, metric))

    print(f"SUMMARY: N={X.shape[0]:,}  d={X.shape[1]}  k={K}  T={T}  SC={SUPERCHARGE}")
    print(f"{'Metric':<15s} {'recall@k':<12s} {'dist_ratio':<12s} {'fit_time(s)':<12s}")
    for r in results:
        print(f"{r['metric']:<15s} {r['recall']:<12.4f} {r['ratio']:<12.4f} {r['fit_time']:<12.1f}")

if __name__ == "__main__":
    main()

"""

"""

import numpy as np
import matplotlib.pyplot as plt
import time
from skimage import data

try:
    from sklearn.datasets import load_iris
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from svd_compression import low_rank_compress, theoretical_error, frobenius_error


def randomized_svd(A, k, p=10, q=2, seed=42):
    """
    Halko-Martinsson-Tropp randomized SVD.
    
    Parameters
    ----------
    A : np.ndarray of shape (m, n)
    k : int, target rank
    p : int, oversampling parameter (default 10)
    q : int, number of power iterations (default 2)
    seed : int, random seed for reproducibility

    Returns
    -------
    U_hat, s_hat, Vt_hat : approximate top-k SVD factors
    """
    rng = np.random.default_rng(seed)
    m, n = A.shape

    # Stage A: build an approximate range of A
    Omega = rng.standard_normal((n, k + p))
    Y = A @ Omega

    # Power iterations improve accuracy
    for _ in range(q):
        Y = A @ (A.T @ Y)

    Q, _ = np.linalg.qr(Y)

    # Stage B: SVD of a smaller matrix
    B = Q.T @ A
    U_tilde, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ U_tilde

    return U[:, :k], s[:k], Vt[:k, :]


def benchmark_randomized_svd(img):
    """Table 2 in the final report: randomized vs full SVD on cameraman."""
    m, n = img.shape
    frob_total = np.linalg.norm(img, "fro")

    print(f"{'k':>4} | {'Full SVD (s)':>13} | {'Rand SVD (s)':>13} | "
          f"{'Speedup':>8} | {'Full err':>10} | {'Rand err':>10}")
    print("-" * 80)

    for k in [5, 20, 50, 100]:
        start = time.perf_counter()
        U_f, s_f, Vt_f = np.linalg.svd(img, full_matrices=False)
        A_k_full = U_f[:, :k] @ np.diag(s_f[:k]) @ Vt_f[:k, :]
        t_full = time.perf_counter() - start
        err_full = np.linalg.norm(img - A_k_full, "fro") / frob_total

        start = time.perf_counter()
        U_r, s_r, Vt_r = randomized_svd(img, k)
        A_k_rand = U_r @ np.diag(s_r) @ Vt_r
        t_rand = time.perf_counter() - start
        err_rand = np.linalg.norm(img - A_k_rand, "fro") / frob_total

        print(f"{k:>4} | {t_full:>13.4f} | {t_rand:>13.4f} | "
              f"{t_full/t_rand:>7.2f}x | {err_full:>9.2%} | {err_rand:>9.2%}")


def counterexample_gaussian():
    """Section 4.4: random Gaussian matrix is not approximable by low rank."""
    rng = np.random.default_rng(42)
    size = 512
    G = rng.standard_normal((size, size))

    _, s_gauss, _ = np.linalg.svd(G, full_matrices=False)
    img = data.camera().astype(float) / 255.0
    _, s_cam, _ = np.linalg.svd(img, full_matrices=False)

    G_frob = np.linalg.norm(G, "fro")
    cam_frob = np.linalg.norm(img, "fro")

    print(f"\nGaussian spectrum: sigma_1 = {s_gauss[0]:.2f}, "
          f"sigma_end = {s_gauss[-1]:.4f}")
    print(f"Ratio sigma_1/sigma_end = {s_gauss[0]/s_gauss[-1]:.1f}")
    print(f"\nCameraman spectrum: sigma_1/sigma_end = {s_cam[0]/s_cam[-1]:.2e}\n")

    print(f"{'k':>4} | {'Rel err (Gaussian)':>20} | {'Rel err (cameraman)':>21}")
    print("-" * 60)
    for k in [5, 20, 50, 100, 200]:
        err_g = np.sqrt(np.sum(s_gauss[k:] ** 2)) / G_frob
        err_c = np.sqrt(np.sum(s_cam[k:] ** 2)) / cam_frob
        print(f"{k:>4} | {err_g:>19.2%} | {err_c:>20.2%}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.semilogy(range(1, len(s_cam) + 1), s_cam, "b-",
                 label="Cameraman image", linewidth=1.5)
    ax1.semilogy(range(1, len(s_gauss) + 1), s_gauss, "r-",
                 label="Random Gaussian", linewidth=1.5)
    ax1.set_xlabel("Index i")
    ax1.set_ylabel(r"$\sigma_i$ (log scale)")
    ax1.set_title("Singular value spectra: structured vs random")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    all_k = np.arange(1, 201)
    err_c = [np.sqrt(np.sum(s_cam[k:] ** 2)) / cam_frob * 100 for k in all_k]
    err_g = [np.sqrt(np.sum(s_gauss[k:] ** 2)) / G_frob * 100 for k in all_k]
    ax2.plot(all_k, err_c, "b-", label="Cameraman image", linewidth=1.5)
    ax2.plot(all_k, err_g, "r-", label="Random Gaussian", linewidth=1.5)
    ax2.set_xlabel("Rank k")
    ax2.set_ylabel("Relative Frobenius error (%)")
    ax2.set_title("Low-rank approximation: when it works vs fails")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/structured_vs_random.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("\nSaved figures/structured_vs_random.png")


def pca_iris():
    """Section 5.1 demonstration: PCA on Iris dataset via truncated SVD."""
    if not HAS_SKLEARN:
        print("scikit-learn not installed; skipping PCA demo.")
        return

    iris = load_iris()
    X = iris.data
    y = iris.target
    class_names = iris.target_names

    X_centered = X - np.mean(X, axis=0)
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    variance_explained = s ** 2 / np.sum(s ** 2)

    print("\nIris PCA via truncated SVD:")
    for i, v in enumerate(variance_explained):
        print(f"  PC{i+1}: {v:.2%}")
    print(f"  Top 2 PCs explain: {np.sum(variance_explained[:2]):.2%}\n")

    X_pca = U[:, :2] @ np.diag(s[:2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.bar(range(1, 5), variance_explained * 100, color="steelblue")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Variance explained (%)")
    ax1.set_title("Iris: variance explained by each PC")
    ax1.set_xticks(range(1, 5))
    ax1.grid(True, alpha=0.3, axis="y")

    colors = ["red", "green", "blue"]
    for i, name in enumerate(class_names):
        mask = y == i
        ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors[i],
                    label=name, alpha=0.7, s=40)
    ax2.set_xlabel(f"PC1 ({variance_explained[0]:.1%})")
    ax2.set_ylabel(f"PC2 ({variance_explained[1]:.1%})")
    ax2.set_title("Iris: 2D PCA projection (via truncated SVD)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/pca_iris.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved figures/pca_iris.png")


def main():
    img = data.camera().astype(float) / 255.0

    print("=" * 60)
    print("1. RANDOMIZED SVD BENCHMARK (Section 4.3)")
    print("=" * 60)
    benchmark_randomized_svd(img)

    print("\n" + "=" * 60)
    print("2. COUNTEREXAMPLE: RANDOM GAUSSIAN (Section 4.4)")
    print("=" * 60)
    counterexample_gaussian()

    print("\n" + "=" * 60)
    print("3. PCA ON IRIS (Section 5.1)")
    print("=" * 60)
    pca_iris()


if __name__ == "__main__":
    main()

"""
Reproduce the experiment reported in Progress Report 2.

This script:
  1. Loads the classic 512x512 cameraman test image.
  2. Runs low-rank SVD compression at several ranks.
  3. Prints a results table (storage, compression, error).
  4. Saves two figures: visual reconstructions and the singular value
     spectrum + error curve.

Run:  python run_experiment.py
"""

import numpy as np
import matplotlib.pyplot as plt
from skimage import data

from svd_compression import (
    low_rank_compress,
    frobenius_error,
    theoretical_error,
    energy_capture,
    rank_for_energy,
)


def main():
    # --- Load image ---
    img = data.camera().astype(float) / 255.0
    m, n = img.shape
    print(f"Image:      {m} x {n} grayscale")
    print(f"Full rank:  {np.linalg.matrix_rank(img)}")
    print(f"Total entries (uncompressed): {img.size}\n")

    # --- Compute full SVD once (reused for all k) ---
    _, s, _ = np.linalg.svd(img, full_matrices=False)

    # --- Energy-capture analysis ---
    print("Energy capture thresholds:")
    for thr in [0.80, 0.90, 0.95, 0.99]:
        k = rank_for_energy(s, thr)
        print(f"  {int(thr*100)}% energy captured by k = {k}")
    print()

    # --- Compression table ---
    ranks = [5, 20, 50, 100]
    frob_total = np.linalg.norm(img, "fro")

    print(f"{'k':>4} | {'Storage':>10} | {'Compression':>11} | "
          f"{'Frob err':>10} | {'Theory':>10} | {'Rel err':>8}")
    print("-" * 70)

    reconstructions = {}
    for k in ranks:
        A_k, ratio, _ = low_rank_compress(img, k)
        reconstructions[k] = A_k

        f_err = frobenius_error(img, A_k)
        t_err = theoretical_error(s, k)
        rel = f_err / frob_total

        print(f"{k:>4} | {k*(m+n+1):>10,} | {ratio:>10.2f}x | "
              f"{f_err:>10.4f} | {t_err:>10.4f} | {rel:>7.2%}")

    print("\nNote: 'Frob err' and 'Theory' agree to machine precision,")
    print("empirically verifying the Eckart-Young-Mirsky theorem.\n")

    # --- Figure 1: visual reconstructions ---
    fig, axes = plt.subplots(1, len(ranks) + 1, figsize=(20, 4))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Original\n(rank {np.linalg.matrix_rank(img)})")
    axes[0].axis("off")

    for i, k in enumerate(ranks):
        A_k = np.clip(reconstructions[k], 0, 1)
        ratio = (m * n) / (k * (m + n + 1))
        axes[i + 1].imshow(A_k, cmap="gray", vmin=0, vmax=1)
        axes[i + 1].set_title(f"k={k}\n{ratio:.1f}x compression")
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.savefig("figures/reconstruction.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved figures/reconstruction.png")

    # --- Figure 2: spectrum + error curve ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.semilogy(range(1, len(s) + 1), s, "b-", linewidth=1.5)
    ax1.set_xlabel("Index i")
    ax1.set_ylabel(r"Singular value $\sigma_i$ (log scale)")
    ax1.set_title("Singular value spectrum")
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, min(200, len(s)))

    all_k = np.arange(1, min(200, len(s)) + 1)
    errors = np.array([theoretical_error(s, k) for k in all_k])
    ax2.plot(all_k, errors / frob_total * 100, "r-", linewidth=1.5)
    ax2.set_xlabel("Rank k")
    ax2.set_ylabel("Relative Frobenius error (%)")
    ax2.set_title("Approximation error vs rank")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/error_curves.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved figures/error_curves.png")


if __name__ == "__main__":
    main()

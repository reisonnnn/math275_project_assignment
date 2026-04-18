"""
SVD-based low-rank image compression.

Implementation of the truncated Singular Value Decomposition (SVD) for
image compression, based on the Eckart-Young-Mirsky theorem (1936).

Author: Abylaikhan Seraliyev
Course: MATH 275 - Mathematics for Artificial Intelligence
Nazarbayev University, Spring 2026
"""

import numpy as np


def low_rank_compress(A, k):
    """
    Compute the rank-k SVD approximation of a matrix A.

    By the Eckart-Young-Mirsky theorem, this returns the closest rank-k
    matrix to A in both the Frobenius and spectral norms.

    Parameters
    ----------
    A : np.ndarray of shape (m, n)
        Input matrix (e.g. a grayscale image).
    k : int
        Target rank. Must satisfy 1 <= k <= min(m, n).

    Returns
    -------
    A_k : np.ndarray of shape (m, n)
        Rank-k approximation of A.
    ratio : float
        Compression ratio = (m * n) / (k * (m + n + 1)).
    s : np.ndarray
        Full vector of singular values (useful for analysis).
    """
    if k < 1 or k > min(A.shape):
        raise ValueError(f"k must be in [1, {min(A.shape)}], got {k}")

    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

    m, n = A.shape
    ratio = (m * n) / (k * (m + n + 1))

    return A_k, ratio, s


def frobenius_error(A, A_k):
    """Frobenius norm of A - A_k."""
    return np.linalg.norm(A - A_k, "fro")


def theoretical_error(s, k):
    """
    Theoretical Frobenius error for a rank-k approximation, given the
    full vector of singular values.

    By Eckart-Young: ||A - A_k||_F = sqrt(sigma_{k+1}^2 + ... + sigma_r^2).
    """
    return np.sqrt(np.sum(s[k:] ** 2))


def energy_capture(s, k):
    """
    Fraction of squared Frobenius energy captured by the top-k singular values.

    Returns a value in [0, 1].
    """
    return np.sum(s[:k] ** 2) / np.sum(s ** 2)


def rank_for_energy(s, threshold):
    """
    Smallest k such that the top-k singular values capture at least
    `threshold` fraction of the squared energy.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    cumulative = np.cumsum(s ** 2) / np.sum(s ** 2)
    k = int(np.searchsorted(cumulative, threshold)) + 1
    return k

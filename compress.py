"""Core functions: load image, SVD, rebuild with top k singular values, storage, error."""
import numpy as np
from PIL import Image


def load_gray(path, max_size=400):
    """Load an image as a 2D NumPy matrix of pixel values (0-255)."""
    img = Image.open(path).convert("L")      # "L" = grayscale
    img.thumbnail((max_size, max_size))      # shrink big photos so it runs fast
    return np.array(img, dtype=float)


def do_svd(A):
    """A = U * diag(s) * Vt. NumPy returns s sorted from largest to smallest."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U, s, Vt


def rebuild(U, s, Vt, k):
    """Rebuild the matrix using only the top k singular values (a rank-k matrix)."""
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


def values_stored(m, n, k):
    """We store k columns of U (m*k), k rows of Vt (k*n) and k singular values."""
    return k * (m + n + 1)


def compression_ratio(m, n, k):
    """Original values divided by stored values."""
    return (m * n) / values_stored(m, n, k)


def relative_error(A, Ak):
    """Frobenius norm = square root of the sum of squares of all entries.
    Error = ||A - Ak|| / ||A||  (works for grayscale and colour arrays)."""
    return float(np.sqrt(np.sum((A - Ak) ** 2)) / np.sqrt(np.sum(A ** 2)))


def error_for_all_k(A, U, s, Vt):
    """Error for k = 1, 2, 3, ... Adds one rank-1 piece (s_i * u_i * v_i^T) at a time."""
    errors = []
    Ak = np.zeros_like(A)
    for i in range(len(s)):
        Ak = Ak + s[i] * np.outer(U[:, i], Vt[i, :])
        errors.append(relative_error(A, Ak))
    return errors


def smallest_k(errors, target):
    """Smallest k whose error is at most the target (e.g. 0.05 = 5% error)."""
    for i in range(len(errors)):
        if errors[i] <= target:
            return i + 1
    return len(errors)

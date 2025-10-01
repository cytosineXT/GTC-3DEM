import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import pade
from numpy.linalg import lstsq
import os
import time  

# ------------------- our replicate version AWE / MBPE, arrording to below -------------------
# [1] D. H. Werner and R. J. Allard, “The simultaneous interpolation of antenna radiation patterns in both the spatial and frequency domains using model-based parameter estimation,” IEEE Trans. Antennas Propag., vol. 48, no. 3, pp. 383–392, Mar. 2000.
# [2] Y. E. Erdemli et al., “Fast RCS pattern fill using AWE technique,” IEEE Trans. Antennas Propag., vol. 46, no. 11, pp. 1752–1753, Nov. 1998.

def normalize_x(x):
    xmin, xmax = np.min(x), np.max(x)
    if xmax - xmin == 0:
        return np.zeros_like(x)
    return 2 * (x - xmin) / (xmax - xmin) - 1.0


def AWE_from_samples(x_samples, y_samples, L=3, M=1, target_length=360):
    """AWE engineering approximation without MoM derivative ：Padé approximation (L,M), Polynomial fitting instead of derivative expansion"""
    x_s = normalize_x(x_samples)
    poly_deg = max(L + M, len(x_s) - 1)
    coeffs = np.polyfit(x_s, y_samples, deg=poly_deg)
    coeffs_asc = coeffs[::-1]

    try:
        p, q = pade(coeffs_asc, M)
    except Exception:
        x_new_norm = np.linspace(-1, 1, target_length)
        return np.polyval(coeffs, x_new_norm)

    x_new_norm = np.linspace(-1, 1, target_length)
    num_vals = p(x_new_norm)
    den_vals = q(x_new_norm)
    den_vals_safe = np.where(np.abs(den_vals) < 1e-12, 1e-12, den_vals)
    return np.real(num_vals / den_vals_safe)


def MBPE_from_samples(x_samples, y_samples, num_order=6, den_order=3, target_length=360):
    """MBPE engineering apply：Padé rational function (n,d)， least squares fitting"""
    x_s = normalize_x(x_samples)
    y_s = y_samples
    A_num = np.vander(x_s, num_order + 1)
    if den_order > 0:
        V_den_rest = np.column_stack([x_s ** j for j in range(1, den_order + 1)])
        A_den = -(y_s[:, None] * V_den_rest)
        A = np.hstack([A_num, A_den])
    else:
        A = A_num

    try:
        coeffs, *_ = lstsq(A, y_s, rcond=None)
    except Exception:
        poly_deg = min(len(x_s) - 1, num_order + den_order)
        coeffs_poly = np.polyfit(x_s, y_s, poly_deg)
        x_new_norm = np.linspace(-1, 1, target_length)
        return np.polyval(coeffs_poly, x_new_norm)

    a_coeffs = coeffs[: num_order + 1]
    if den_order > 0:
        b_rest = coeffs[num_order + 1 :]
        den_coeffs = np.concatenate(([1.0], b_rest))
    else:
        den_coeffs = np.array([1.0])

    x_new_norm = np.linspace(-1, 1, target_length)
    num_vals = np.polyval(a_coeffs, x_new_norm)
    den_vals = np.polyval(den_coeffs[::-1], x_new_norm) if len(den_coeffs) > 1 else np.ones_like(x_new_norm)
    den_vals_safe = np.where(np.abs(den_vals) < 1e-12, 1e-12, den_vals)
    return np.real(num_vals / den_vals_safe)


# ------------------- sample strategy -------------------
def sample_indices_uniform(total_len, n_samples):
    if n_samples >= total_len:
        return np.arange(total_len)
    return np.linspace(0, total_len - 1, n_samples, dtype=int)


def sample_indices_random(total_len, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    if n_samples >= total_len:
        return np.arange(total_len)
    return np.sort(rng.choice(np.arange(total_len), size=n_samples, replace=False))

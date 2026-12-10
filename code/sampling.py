"""
30509 — High-Dimensional Integration to Estimate Insurance Losses

Complete the functions below using the formulas in the assignment.
These functions will be used by 'experiments.py' to run both tasks.

Throughout this file:
- x is an array with shape (n, d): one sampled point per row.
- Density values, conditional expected losses, and contributions are arrays of length n.
- mean and tau are single numbers shared by all d coordinates.
- tau always denotes a standard deviation; tau**2 is a variance.

If already provided, keep the function names, arguments, and return formats unchanged.
When you implement a function, remove the 'raise NotImplementedError' line and replace it with your code.
"""

import numpy as np
import numpy.random as rng

# Assignment settings: do not change these.
ETA = 0.7
MIN_TAU = 0.25


def normal_density(x, mean=0.0, tau=1.0):
    """
    Evaluate the Gaussian density 'r_t' at each point in x.

    The coordinates are independent, each with the given mean and
    standard deviation tau. The default values give the original
    density p.

    Parameters
    ----------
    - x : array of shape (n, d), Points at which to evaluate the density.
    - mean : float, Shared coordinate mean.
    - tau : positive float, Shared coordinate standard deviation.

    Returns
    -------
    - density : array of length n, One joint density value per point, including the Gaussian
        normalizing factor. This function does not generate samples.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array of shape (n, d).")
    if not (tau > 0.0 and np.isfinite(tau)):
        raise ValueError("tau must be strictly positive and finite.")

    d = x.shape[1]
    var = float(tau) ** 2
    diff = x if mean == 0.0 else x - mean
    # Compute squared Euclidean distance per row without allocating an extra (n, d) array.
    sq_dist = np.einsum("ij,ij->i", diff, diff)
    # Sum the log-normalizer and quadratic exponent before exponentiating once.
    log_density = -0.5 * d * np.log(2.0 * np.pi * var) - 0.5 * sq_dist / var
    return np.exp(log_density)


def score_terms(x, two_regions=False):
    """
    Calculate the conditional expected claim costs for a batch of facility risk profiles.
    Use a = s = 1, as specified in the assignment.

    Parameters
    ----------
    - x : array of shape (n, d), Each row represents one facility profile, and each column one risk factor.
    - two_regions : bool, False for Task 1 (one claim mechanism); True for Task 2 (two claim mechanisms).

    Returns
    -------
    - plus, minus : two arrays of length n
        If two_regions is False (task 1):
            Return 'plus' as the f(x) for each facility profile and 'minus' as an array of zeros.
        If two_regions is True:
            Return 'plus' as f_+(x) and 'minus' as f_-(x) for each facility profile.
            Include the factor 1/2 in each term.
    In both cases, plus + minus gives the total conditional expected claim cost f(x).

    Hint
    ----
    First calculate each facility profile’s squared distance from the relevant risk configuration by summing across risk factors.
    Then apply the exponential in the loss formula.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array of shape (n, d).")

    diff_plus = x - 1.0
    sq_dist_plus = np.einsum("ij,ij->i", diff_plus, diff_plus)
    exp_plus = np.exp(-0.5 * sq_dist_plus)

    if not two_regions:
        minus = np.zeros(x.shape[0], dtype=np.float64)
        return exp_plus, minus

    diff_minus = x + 1.0
    sq_dist_minus = np.einsum("ij,ij->i", diff_minus, diff_minus)
    plus = 0.5 * exp_plus
    minus = 0.5 * np.exp(-0.5 * sq_dist_minus)
    return plus, minus


def draw_proposal(n, d, mean, tau, epsilon):
    """
    Generate points from the current mixture proposal q_t.

    Independently for each point, choose between the original
    distribution p and the learned Gaussian r_t, as described
    in Section 2.3 of the pdf.

    Parameters
    ----------
    - n : int, Number of points to generate.
    - d : int, Number of coordinates per point.
    - mean, tau : floats, Shared mean and standard deviation of r_t.
    - epsilon : float, Probability of selecting p.

    Returns
    -------
    - points : array of shape (n, d), One generated point per row.
    """
    if not (tau > 0.0 and np.isfinite(tau)):
        raise ValueError("tau must be strictly positive and finite.")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError("epsilon must lie in [0, 1].")

    points = rng.standard_normal((n, d))

    if epsilon == 1.0:
        return points
    if epsilon == 0.0:
        points *= tau
        points += mean
        return points

    # Draw from p with probability epsilon, and from r_t with probability 1 - epsilon.
    from_learned = rng.random(n) >= epsilon
    scales = np.where(from_learned, tau, 1.0)[:, None]
    shifts = np.where(from_learned, mean, 0.0)[:, None]
    points *= scales
    points += shifts
    return points


def proposal_density(x, mean, tau, epsilon):
    """
    Evaluate the mixture proposal density q_t at each point in x.

    Parameters
    ----------
    - x : array of shape (n, d), Points at which to evaluate the density.
    - mean, tau : floats, Shared mean and standard deviation of r_t.
    - epsilon : float, Probability of selecting p.

    Returns
    -------
    - density : array of length n, that is epsilon * p(x) + (1 - epsilon) * r_t(x).
    """
    if not (tau > 0.0 and np.isfinite(tau)):
        raise ValueError("tau must be strictly positive and finite.")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError("epsilon must lie in [0, 1].")

    if epsilon == 0.0:
        return normal_density(x, mean=mean, tau=tau)
    if epsilon == 1.0 or (mean == 0.0 and tau == 1.0):
        return normal_density(x, mean=0.0, tau=1.0)

    p_vals = normal_density(x, mean=0.0, tau=1.0)
    r_vals = normal_density(x, mean=mean, tau=tau)
    return epsilon * p_vals + (1.0 - epsilon) * r_vals


def contributions(x, q, two_regions, crude=False):
    """
    Compute the weighted contribution of each point used to estimate the integral.

    Parameters
    ----------
    - x : array of shape (n, d), sampled points at which to evaluate the contribution.
    - q : array of length n, Proposal density values at each point.
    - two_regions : bool, False for Task 1; True for Task 2.
    - crude : bool,
        If True, use the two arrays returned by score_terms directly as contributions: z_plus = f_+(x), z_minus = f_-(x).
        If False, multiply both arrays by p(x) / q.
        For Task 1, these arrays are f(x) and zeros. For Task 2, they are f_+(x) and f_-(x).

    Returns
    -------
    - z, z_plus, z_minus : three arrays of length n, Total contributions and their two components.
        z must equal z_plus + z_minus.
        For Task 1, z_minus contains zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    plus, minus = score_terms(x, two_regions=two_regions)

    if crude:
        z_plus = plus
        z_minus = minus
        z = z_plus + z_minus
        return z, z_plus, z_minus

    q = np.asarray(q, dtype=np.float64)
    if q.shape != (x.shape[0],):
        raise ValueError("q must be a 1D array of length n.")
    if np.any(q <= 0.0) or not np.all(np.isfinite(q)):
        raise ValueError("Proposal density q must be strictly positive and finite.")

    # Compute the importance weight p(x) / q(x) once and apply it to each term.
    weights = normal_density(x, mean=0.0, tau=1.0) / q
    z_plus = plus * weights
    z_minus = minus * weights if two_regions else minus
    z = z_plus + z_minus
    return z, z_plus, z_minus


def normalized_contributions(z):
    """
    Rescale the contributions so that they sum to one.

    Parameters
    ----------
    - z : array of length n, Nonnegative contributions from one batch.

    Returns
    -------
    - alpha : array of length n, Normalized contributions used for learning and ESS.

    Check that the sum of z is positive and finite before dividing.
    """
    z = np.asarray(z, dtype=np.float64)
    if np.any(z < 0.0) or not np.all(np.isfinite(z)):
        raise ValueError("Contributions z must be finite and nonnegative.")

    total = float(np.sum(z))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Sum of contributions must be positive and finite.")

    return z / total


def effective_sample_size(z):
    """
    Calculate the contribution effective sample size, ESS_Z.

    Parameters
    ----------
    - z : array of length n, Contributions from one learning or final batch.

    Returns
    -------
    - ess : float, ESS_Z as defined in the assignment. Return the ESS itself,
        not the fraction ESS_Z/n.
    """
    alpha = normalized_contributions(z)
    return float(1.0 / np.dot(alpha, alpha))


def update_parameters(x, alpha, mean, tau):
    """
    Update the learned Gaussian using the current learning batch.

    Calculate the suggested mean and variance from x and alpha.
    Then combine them with the current parameters using eta=0.7
    and enforce the minimum standard deviation tau_min=0.25.

    Parameters
    ----------
    - x : array of shape (n, d), Points from the current learning batch only.
    - alpha : array of length n, Normalized contributions for those points.
    - mean, tau : floats, Mean and standard deviation used to generate this batch.

    Returns
    -------
    - new_mean, new_tau : two floats, Updated shared mean and standard deviation.

    The smoothing formula combines variances. Take the square
    root of the updated variance before returning new_tau.
    """
    x = np.asarray(x, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if x.ndim != 2 or alpha.shape != (x.shape[0],):
        raise ValueError("x must have shape (n, d) and alpha must have shape (n,).")

    # Eq. (10): suggested shared mean and variance across all d risk factors.
    row_means = np.mean(x, axis=1)
    suggested_mean = float(np.dot(alpha, row_means))

    diff = x - suggested_mean
    row_sq_devs = np.einsum("ij,ij->i", diff, diff) / x.shape[1]
    suggested_var = float(np.dot(alpha, row_sq_devs))

    # Eq. (11): smooth mean and variance with eta, enforcing the variance floor tau_min^2.
    new_mean = float((1.0 - ETA) * mean + ETA * suggested_mean)
    new_var = max(MIN_TAU ** 2, (1.0 - ETA) * (float(tau) ** 2) + ETA * suggested_var)
    new_tau = float(np.sqrt(new_var))
    return new_mean, new_tau

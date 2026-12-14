"""Numerical routines for the insurance loss experiments.

Each row of x is one facility and each column is a risk factor.
Densities, costs and contributions have one value per facility.
The Gaussian shares a mean and standard deviation across coordinates.
"""

import numpy as np
import numpy.random as rng

# Assignment settings: do not change these.
ETA = 0.7
MIN_TAU = 0.25


def _row_squared_norms(x):
    """Sum the squares across the d columns of each of the n rows."""
    # Equivalent to (x * x).sum(axis=1), without a second n-by-d array.
    return np.einsum("ij,ij->i", x, x)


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
    sq_dist = _row_squared_norms(diff)
    # Summing log densities avoids multiplying d small factors in a loop.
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
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array of shape (n, d).")

    # The two mechanisms differ only in the sign of their center.
    plus = np.exp(-0.5 * _row_squared_norms(x - 1.0))
    if not two_regions:
        return plus, np.zeros_like(plus)

    minus = np.exp(-0.5 * _row_squared_norms(x + 1.0))
    return 0.5 * plus, 0.5 * minus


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
    # One choice per facility. Broadcasting (n, 1) across (n, d) keeps the whole row together.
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

    # Either component can generate x, so the denominator includes both densities.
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
        # Sampling from p makes the density ratio one.
        return plus + minus, plus, minus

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
    # Equal shares give ESS = n. A single nonzero share gives ESS = 1.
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

    # Each facility gets one weight, shared by its d readings.
    row_means = np.mean(x, axis=1)
    suggested_mean = float(np.dot(alpha, row_means))

    # Center every reading on the same proposed mean. Row means alone lose within-row variation.
    diff = x - suggested_mean
    row_sq_devs = _row_squared_norms(diff) / x.shape[1]
    suggested_var = float(np.dot(alpha, row_sq_devs))

    # Eq. (11): smooth mean and variance with eta, enforcing the variance floor tau_min^2.
    new_mean = float((1.0 - ETA) * mean + ETA * suggested_mean)
    new_var = max(MIN_TAU ** 2, (1.0 - ETA) * (float(tau) ** 2) + ETA * suggested_var)
    new_tau = float(np.sqrt(new_var))
    return new_mean, new_tau

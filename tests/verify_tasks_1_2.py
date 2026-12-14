"""Substantive verification suite for the sampling and experiment functions."""

import sys
from pathlib import Path
import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE_DIR))

import sampling as s
import experiments as exp


def test_normal_density():
    x = np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]])
    got = s.normal_density(x, mean=0.5, tau=0.7)
    d = 2
    var = 0.7 ** 2
    expected = (2.0 * np.pi * var) ** (-d / 2) * np.exp(
        -np.sum((x - 0.5) ** 2, axis=1) / (2.0 * var)
    )
    assert np.allclose(got, expected, rtol=1e-13, atol=0.0)

    # High-dimensional stability check at d = 50.
    rng_local = np.random.default_rng(123)
    x50 = rng_local.standard_normal((1000, 50))
    p50 = s.normal_density(x50)
    assert p50.shape == (1000,)
    assert np.all(np.isfinite(p50)) and np.all(p50 > 0.0)


def test_score_terms():
    d = 10
    x = np.vstack([np.ones(d), -np.ones(d), np.zeros(d)])

    plus1, minus1 = s.score_terms(x, two_regions=False)
    assert np.isclose(plus1[0], 1.0)
    assert np.isclose(plus1[1], np.exp(-2.0 * d))
    assert np.isclose(plus1[2], np.exp(-0.5 * d))
    assert np.all(minus1 == 0.0)

    plus2, minus2 = s.score_terms(x, two_regions=True)
    assert np.isclose(plus2[0], 0.5)
    assert np.isclose(minus2[1], 0.5)
    assert np.isclose(plus2[2], minus2[2])
    assert np.allclose(plus2 + minus2, np.array([
        0.5 + 0.5 * np.exp(-2.0 * d),
        0.5 * np.exp(-2.0 * d) + 0.5,
        np.exp(-0.5 * d),
    ]))


def test_zero_variance_optimal_proposal():
    """
    Substantive math check:
    For Task 1, f(x) p(x) is proportional to N(0.5 * 1_d, 0.5 * I_d).
    Evaluating IS with q* = N(0.5 * 1_d, (1/sqrt(2))^2 I_d) must make
    Z(Y_i) = J_d identically for every sample, giving relative error ~ 0
    and ESS_Z / N = 1.0 across all d in {10, 25, 50}.
    """
    np.random.seed(42)
    m_star = 0.5
    tau_star = 1.0 / np.sqrt(2.0)

    for d in exp.DIMENSIONS:
        x = s.draw_proposal(5000, d, m_star, tau_star, epsilon=0.0)
        # Also confirm draw_proposal(epsilon=0) draws from N(m_star, tau_star^2).
        assert abs(np.mean(x) - m_star) < 0.02
        assert abs(np.var(x) - tau_star ** 2) < 0.02
        q = s.proposal_density(x, m_star, tau_star, epsilon=0.0)
        z, z_plus, z_minus = s.contributions(x, q, two_regions=False, crude=False)
        exact = exp.exact_integral(d)

        rel_err = abs(np.mean(z) - exact) / exact
        ess_frac = s.effective_sample_size(z) / len(z)

        assert np.allclose(z, exact, rtol=1e-12, atol=0.0), f"d={d}: Z not constant!"
        assert np.allclose(z_plus, z, rtol=1e-12, atol=0.0)
        assert np.all(z_minus == 0.0)
        assert rel_err < 1e-13, f"d={d}: rel_err={rel_err}"
        assert abs(ess_frac - 1.0) < 1e-12, f"d={d}: ess_frac={ess_frac}"


def test_mixture_moments_and_density():
    np.random.seed(7)
    n, d = 100_000, 10
    mean, tau, eps = 0.8, 0.6, 0.2
    x = s.draw_proposal(n, d, mean, tau, eps)
    # Marginal mean E[X_j] = (1 - eps) * mean
    expected_mean = (1.0 - eps) * mean
    # Marginal second moment E[X_j^2] = eps * 1 + (1 - eps) * (mean^2 + tau^2)
    expected_second = eps * 1.0 + (1.0 - eps) * (mean ** 2 + tau ** 2)
    # Cross-coordinate covariance Cov(X_0, X_1) = eps * (1 - eps) * mean^2
    # (verifies component choice is row-wise per profile, not independent per coordinate).
    expected_cov = eps * (1.0 - eps) * (mean ** 2)
    sample_cov = float(np.cov(x[:, 0], x[:, 1])[0, 1])
    assert abs(np.mean(x) - expected_mean) < 0.01
    assert abs(np.mean(x ** 2) - expected_second) < 0.02
    assert abs(sample_cov - expected_cov) < 0.01

    # Direct check of mixture proposal_density against weighted Gaussian sum.
    pts = x[:200]
    q_got = s.proposal_density(pts, mean, tau, eps)
    q_expected = eps * s.normal_density(pts, 0.0, 1.0) + (1.0 - eps) * s.normal_density(pts, mean, tau)
    assert np.allclose(q_got, q_expected, rtol=1e-13, atol=0.0)


def test_normalized_and_ess():
    z_uniform = np.full(100, 3.7)
    alpha = s.normalized_contributions(z_uniform)
    assert np.isclose(np.sum(alpha), 1.0)
    assert np.isclose(s.effective_sample_size(z_uniform), 100.0)

    z_spike = np.zeros(100)
    z_spike[17] = 1e-40
    assert np.isclose(s.effective_sample_size(z_spike), 1.0)

    for bad in (np.zeros(5), np.array([1.0, -0.1]), np.array([1.0, np.nan])):
        try:
            s.normalized_contributions(bad)
            raise AssertionError("Should have raised ValueError")
        except ValueError:
            pass


def test_update_parameters_exact_and_floor():
    # Exact hand check with 2 points in d=2.
    x = np.array([[1.0, 3.0], [5.0, 7.0]])
    alpha = np.array([0.25, 0.75])
    # Row means: [2.0, 6.0] -> m_tilde = 0.25*2 + 0.75*6 = 5.0
    # Squared devs from 5.0: row0: ((1-5)^2+(3-5)^2)/2 = 10.0; row1: ((5-5)^2+(7-5)^2)/2 = 2.0
    # v_tilde = 0.25*10 + 0.75*2 = 4.0
    m_new, tau_new = s.update_parameters(x, alpha, mean=1.0, tau=2.0)
    expected_m = 0.3 * 1.0 + 0.7 * 5.0
    expected_var = 0.3 * (2.0 ** 2) + 0.7 * 4.0
    assert np.isclose(m_new, expected_m)
    assert np.isclose(tau_new, np.sqrt(expected_var))

    # Variance floor check: identical points give v_tilde = 0; with small tau=0.25 -> stays 0.25.
    x_const = np.ones((10, 5))
    alpha_u = np.full(10, 0.1)
    _, tau_floored = s.update_parameters(x_const, alpha_u, mean=1.0, tau=0.25)
    assert np.isclose(tau_floored, s.MIN_TAU)


def test_run_once_contract_and_determinism():
    expected_keys = {
        "task", "dimension", "method", "seed", "estimate", "final_size",
        "ess_fraction", "final_mean", "final_tau",
        "positive_estimate", "negative_estimate",
    }
    for method in exp.METHODS:
        seed = exp.seed_for_run(1, 10, method, 1)
        res1, traj1 = exp.run_once(1, 10, method, seed)
        res2, traj2 = exp.run_once(1, 10, method, seed)
        assert set(res1.keys()) == expected_keys
        assert res1 == res2 and traj1 == traj2
        assert res1["positive_estimate"] == ""
        assert res1["negative_estimate"] == ""
        if method.startswith("adaptive"):
            assert res1["final_size"] == exp.FINAL_SIZE
            assert len(traj1) == exp.ROUNDS + 1
            assert [t["round"] for t in traj1] == list(range(exp.ROUNDS + 1))
            assert traj1[0]["pilot_ess"] == ""
            assert traj1[0]["mean"] == 0.0 and traj1[0]["tau"] == 1.0
            assert all(0.0 < t["pilot_ess"] <= exp.BATCH_SIZE for t in traj1[1:])
        else:
            assert res1["final_size"] == exp.FIXED_SIZE
            assert traj1 == []
            assert res1["final_mean"] == "" and res1["final_tau"] == ""


def test_run_once_draw_trace():
    """Verify adaptive run draws 5x4,000 pilot batches + 1x20,000 final batch with frozen q_5 and no reseeding."""
    calls = []
    orig_draw = exp.draw_proposal
    orig_seed = exp.rng.seed
    seed_calls = []

    def traced_draw(n, d, mean, tau, epsilon):
        calls.append((n, d, mean, tau, epsilon))
        return orig_draw(n, d, mean, tau, epsilon)

    def traced_seed(seed_val):
        seed_calls.append(seed_val)
        return orig_seed(seed_val)

    exp.draw_proposal = traced_draw
    exp.rng.seed = traced_seed
    try:
        seed = exp.seed_for_run(1, 25, "adaptive_0.2", 1)
        res, traj = exp.run_once(1, 25, "adaptive_0.2", seed)
    finally:
        exp.draw_proposal = orig_draw
        exp.rng.seed = orig_seed

    assert seed_calls == [seed], "RNG must be seeded exactly once per run."
    assert len(calls) == exp.ROUNDS + 1
    assert sum(c[0] for c in calls) == exp.FIXED_SIZE
    assert [c[0] for c in calls] == [exp.BATCH_SIZE] * exp.ROUNDS + [exp.FINAL_SIZE]
    # Round 0 uses initial (0.0, 1.0); each subsequent draw uses the updated parameters from traj.
    for idx in range(exp.ROUNDS + 1):
        assert calls[idx][2] == traj[idx]["mean"]
        assert calls[idx][3] == traj[idx]["tau"]
        assert calls[idx][4] == 0.2
    assert calls[-1][2] == res["final_mean"] and calls[-1][3] == res["final_tau"]


def test_paired_contributions():
    """The Task 1 reflection must give the same contribution for every facility."""
    rng = np.random.default_rng(42)
    for d in exp.DIMENSIONS:
        x = rng.standard_normal((1000, d))
        y = 1.0 - x
        crude, _, _ = s.contributions(x, None, False, crude=True)
        fixed, _, _ = s.contributions(y, s.normal_density(y, mean=1.0), False)
        np.testing.assert_allclose(fixed, crude, rtol=1e-12, atol=0)


def test_two_mechanisms():
    """Check the two costs independently of the vectorized scoring routine."""
    x = np.array([[1., 1.], [-1., -1.], [0., 0.]])
    q = s.proposal_density(x, 0.4, 0.8, 0.2)
    total, plus, minus = s.contributions(x, q, True)
    weights = s.normal_density(x) / q
    expected = 0.5 * np.exp(-np.array([0., 4., 1.]))
    np.testing.assert_allclose(plus, weights * expected)
    np.testing.assert_allclose(minus, weights * expected[[1, 0, 2]])
    np.testing.assert_allclose(total, plus + minus)

    for method in ("crude", "adaptive_0", "adaptive_0.2"):
        result, _ = exp.run_once(2, 25, method, exp.seed_for_run(2, 25, method, 1))
        combined = result["positive_estimate"] + result["negative_estimate"]
        np.testing.assert_allclose(combined, result["estimate"], rtol=1e-12, atol=0)


def test_summarize():
    mock_rows = [
        {"task": 1, "dimension": 25, "method": "fixed", "relative_error": 0.3, "ess_fraction": 0.1},
        {"task": 1, "dimension": 10, "method": "crude", "relative_error": 0.04, "ess_fraction": 0.05},
        {"task": 1, "dimension": 10, "method": "crude", "relative_error": 0.02, "ess_fraction": 0.07},
        {"task": 1, "dimension": 10, "method": "crude", "relative_error": 0.10, "ess_fraction": 0.01},
    ]
    out = exp.summarize(mock_rows)
    assert len(out) == 2
    assert (out[0]["dimension"], out[0]["method"]) == (10, "crude")
    assert out[0]["runs"] == 3
    assert np.isclose(out[0]["median_relative_error"], 0.04)
    assert np.isclose(out[0]["minimum_relative_error"], 0.02)
    assert np.isclose(out[0]["maximum_relative_error"], 0.10)
    assert np.isclose(out[0]["median_ess_fraction"], 0.05)
    assert (out[1]["dimension"], out[1]["method"]) == (25, "fixed")


if __name__ == "__main__":
    for fn in (
        test_normal_density,
        test_score_terms,
        test_zero_variance_optimal_proposal,
        test_mixture_moments_and_density,
        test_normalized_and_ess,
        test_update_parameters_exact_and_floor,
        test_run_once_contract_and_determinism,
        test_run_once_draw_trace,
        test_paired_contributions,
        test_two_mechanisms,
        test_summarize,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL VERIFICATION CHECKS PASSED.")

"""Check the facility examples and the two theoretical shares in Section 3.3."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2, f


def check_lines():
    a = 0.3 + 0.5 * np.eye(5)
    b = np.full((5, 5), 0.3)
    b[0] = 0.8
    for peak in (-1, 1):
        assert np.isclose(((a - peak)**2).sum(), ((b - peak)**2).sum())
    for x, within in [(a, 1), (b, 0)]:
        assert np.isclose(((x - x.mean(axis=1, keepdims=True))**2).sum(), within)
        assert np.isclose(((x - x.mean())**2).sum(), 1)
    # For L ~ chi-square(4) and W ~ chi-square(20), P(c*L > W).
    for c, expected in [(1, 0.005859375), (5, 0.43068155437)]:
        share = f.sf(5 / c, 4, 20)
        integral = quad(lambda w: chi2.pdf(w, 20) * chi2.sf(w / c, 4), 0, np.inf)[0]
        assert abs(share - integral) < 1e-10 and abs(share - expected) < 1e-10
        print("Draw share" if c == 1 else "Modified loss share", share)


if __name__ == "__main__":
    check_lines()

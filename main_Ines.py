import numpy as np

from src import Problem3
from src.solver.scenario3.candidates_kmeans import kmeans_candidates, k_from_quantiles


def test_kmeans_candidates():
    # k_from_quantiles: k = k_min + q * (k_max - k_min), rounded half up, no repeats
    assert k_from_quantiles(3, 11, (0.25, 0.5, 0.75)) == {5, 7, 9}
    assert k_from_quantiles(2, 3, (0.25, 0.5, 0.75)) == {2, 3}

    for instance in [1, 5, 7]:
        p = Problem3(instance, include_tare=True, include_build=False)
        c = kmeans_candidates(p, verbose=True)

        # same format as grid_candidates: numpy array (k, 2) in hm, no NaN
        assert c.ndim == 2 and c.shape[1] == 2 and len(c) >= 1, f"kmeans: shape {c.shape}"
        assert np.all(np.isfinite(c)), "kmeans: NaN or inf in the candidates"

        # no two candidates closer than 100 m (remove_duplicates)
        d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        assert d.min() >= 1.0, f"kmeans: two candidates at {d.min():.2f} hm"

        # same seed -> same candidates
        assert np.array_equal(c, kmeans_candidates(p)), "kmeans: not reproducible"

    print("All checks passed")


if __name__ == '__main__':
    test_kmeans_candidates()

    # Plot k-means candidates (scenario 3)
    for instance in [1, 7]:
        p3 = Problem3(instance, include_tare=True, include_build=False)
        candidates = kmeans_candidates(p3)
        p3.plot_candidates(candidates, "kmeans", save_fig=True, show_fig=True)
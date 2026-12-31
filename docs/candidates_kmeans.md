# Candidate refrigerator sites: k-means (scenario 3)

Code: `src/solver/scenario3/candidates_kmeans.py`, function `kmeans_candidates`.

## From the brief

- **The depot is a candidate site.** As for the grid, it is not returned by `kmeans_candidates`; it is added when the candidates are used.

## Assumptions

1. **k-means on the clients only** (the depot is excluded), with `sklearn.cluster.KMeans` and a fixed seed, so the candidates are reproducible.

2. **Upper bound k_UB: every client within 3 km of its centroid.** Linked to the bike rule (round trip ≤ 6 km). With k_UB refrigerators every client has one at bike distance, so more refrigerators mostly add emissions.

3. **k\*: elbow of the inertia curve** for k = 1..k_UB (kneedle method).

4. **Values of k: k\*, k_UB and quantiles of [1, k\*] and [k\*, k_UB].** By default the midpoint of each interval (`quantiles_low=(0.5,)`, `quantiles_high=(0.5,)`); quartiles or other percentiles are a sensitivity analysis. Values below k\* are kept because the location-routing model may open few refrigerators, and the centroids of few large clusters are sites that no larger k gives.

5. **Extra sites on the 3 km circles**, only for clients that can bike (demand ≤ 500 kg): for each client too far from its centroid, the point of its circle towards the centroid, and the intersection of two such circles closest to the centroid.

6. **A refrigerator may coincide with a client**, and candidates closer than 100 m are merged.

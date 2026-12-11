# Candidate refrigerator sites: grid (scenario 3)

Code: `src/solver/scenario3/candidates_grid.py`, function `grid_candidates`.

## From the brief

- **The depot is a candidate site.** The brief allows a refrigerator at the depot, so the depot coordinates are always included in the candidates. This should be added when the candidate's functions are called.

## Assumptions

1. **A refrigerator may coincide with a client.** For simplicity, we do not forbid a candidate site at (or very close to) a client location. This is a simplification.

2. **Cell size: 3 km by default.** Linked to the bike rule (round trip ≤ 6 km, so the refrigerator at most 3 km from the client). It is a parameter (`size_km`), other values are a sensitivity analysis.
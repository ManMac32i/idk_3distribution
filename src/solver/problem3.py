import os
import numpy as np
import plotly.graph_objects as go

from ..problem import Problem
from ..helpers.configuration import RESULTS_FOLDERS, HM_PER_KM


class Problem3(Problem):
    def __init__(self, instance, include_tare, include_build):
        super().__init__(instance, include_tare, include_build)

    def plot_candidates(self,
                        candidates,
                        method_name,
                        size_km=None,
                        save_fig=False,
                        show_fig=True,
                        test_mode=True):
        """Plot the clients, the depot and the candidate refrigerator sites.

        Args:
            candidates: numpy array (k, 2) in hm, output of grid / k-means candidates.
            method_name: name shown in the title and used in the file name (e.g. "grid", "kmeans").
            size_km: if given, draw the grid lines (cells of side size_km starting at the
                     minimum x and y of coords_hm, the same origin as the grid candidates).
            save_fig: save the figure as HTML in <local_results|results>/scenario3/.
            show_fig: open the figure in the browser.
            test_mode: save in local_results (True) or in the shared results folder (False).
        """
        fig = go.Figure()

        # grid lines (one trace, segments separated by None, so the legend can hide them)
        if size_km is not None:
            cell = size_km * HM_PER_KM
            xmin, ymin = self.coords_hm.min(axis=0)
            xmax, ymax = self.coords_hm.max(axis=0)
            # number of cells needed to cover the box (same count as the while loops of the grid)
            n_cols = max(1, int(np.ceil((xmax - xmin) / cell)))
            n_rows = max(1, int(np.ceil((ymax - ymin) / cell)))
            x_end = xmin + n_cols * cell
            y_end = ymin + n_rows * cell

            line_x = []
            line_y = []
            for c in range(n_cols + 1):        # vertical lines
                x = xmin + c * cell
                line_x += [x, x, None]
                line_y += [ymin, y_end, None]
            for r in range(n_rows + 1):        # horizontal lines
                y = ymin + r * cell
                line_x += [xmin, x_end, None]
                line_y += [y, y, None]

            fig.add_trace(go.Scatter(x=line_x, y=line_y, mode="lines",
                                     line=dict(color="lightgrey", width=1),
                                     name=f"grid ({size_km} km)", hoverinfo="skip"))

        # clients (the demand is shown when hovering)
        clients = self.coords_hm[1:]
        demands = self.demands_kg[1:]
        fig.add_trace(go.Scatter(x=clients[:, 0], y=clients[:, 1], mode="markers",
                                 marker=dict(size=8, color="#636EFA"),
                                 name="clients",
                                 text=[f"client {k}<br>demand {int(d)} kg" for k, d in enumerate(demands, start=1)],
                                 hovertemplate="%{text}<extra></extra>"))

        # candidate refrigerator sites
        fig.add_trace(go.Scatter(x=candidates[:, 0], y=candidates[:, 1], mode="markers",
                                 marker=dict(size=10, symbol="x", color="#EF553B"),
                                 name=f"candidates ({len(candidates)})",
                                 text=[f"candidate {s}" for s in range(len(candidates))],
                                 hovertemplate="%{text}<br>(%{x:.1f}, %{y:.1f})<extra></extra>"))

        # depot
        fig.add_trace(go.Scatter(x=[self.coords_hm[0, 0]], y=[self.coords_hm[0, 1]], mode="markers",
                                 marker=dict(size=14, symbol="square", color="black"),
                                 name="depot"))

        title = f"Instance {self.instance}. Candidate sites: {method_name}"
        if size_km is not None:
            title += f" (cell {size_km} km)"
        fig.update_layout(title=title, xaxis_title="x (hm)", yaxis_title="y (hm)",
                          yaxis_scaleanchor="x")

        if save_fig:
            folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
            os.makedirs(f"{folder}/scenario3", exist_ok=True)
            path = f"{folder}/scenario3/candidates_{method_name}_instance_{self.instance}.html"
            fig.write_html(path)
            print(f"Plot saved to {path}")
        if show_fig:
            fig.show()
        return fig

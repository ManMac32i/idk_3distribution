import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from collections import defaultdict

from ..problem import Problem
from ..helpers.configuration import RESULTS_FOLDERS, VEHICLE_WEIGHTS
from .scenario2 import gurobi, simulated_annealing, clarke_wright

class Problem2(Problem):
    """
        Scenario 2 (Routing, 1-to-all CVRP): a fleet of trucks delivers the goods from the depot to the clients.
        - truck capacity = CAPACITY of the instance file (not CAPACITIES["truck"] = 21 t of the base case)
        - CO2 of each arc computed with get_co2 (same formula as scenario 1):
          load carried on the arc + empty truck weight (if include_tare)
          + building emissions of the truck spread over its lifespan in km (if include_build)

        Each solution method lives in its own module of src/solver/scenario2/ and returns the
        solution as arcs (i, j, q in tonnes) plus metadata. This class keeps the common code:
        running each method, saving the results in the common CSV format and plotting them.
        The Gurobi method also returns a summary of its log;
    """

    def __init__(self,
                 instance,
                 include_tare,
                 include_build):
        super().__init__(instance, include_tare, include_build)

    def compute_distance_matrix(self):
        # distance matrix (km) between depot (0) and clients (1..n)
        self.calculate_distance_matrix_km()
        return self.distance_matrix_km

    def save_solution_csv(self,
                          solution,
                          meta,
                          method_name,
                          test_mode=True):
        """Save a scenario 2 solution in the common CSV format of every method.

        Format: one ``# key: value`` line for truck_tare_kg (empty truck weight in configuration.py)
        and per entry of ``meta``, then a header row
        ``i,j,q`` and one row per arc used (q = load on the arc in tonnes).
        If ``solution`` is None only the metadata is written.

        The file is ``<results folder>/scenario2/<method_name>_instance_<k>.csv``,
        in the local folder if ``test_mode`` else in the shared one.
        Returns the path of the file.
        """
        destination_folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
        results_dir = f"{destination_folder}/scenario2"
        os.makedirs(results_dir, exist_ok=True)
        path = f"{results_dir}/{method_name}_instance_{self.instance}.csv"

        meta = {"truck_tare_kg": VEHICLE_WEIGHTS["truck"], **meta}

        with open(path, "w") as f:
            for k, v in meta.items():
                f.write(f"# {k}: {v}\n")
            if solution is not None:
                solution.to_csv(f, index=False, lineterminator="\n")  # avoid blank lines on Windows
        return path

    def solve_gurobi(self,
                     time_limit=600,
                     gap_limit=0.01,
                     seed=None,
                     threads=None,
                     add_optional_cuts=False,
                     verbose=False,
                     test_mode=True,
                     results_fname_prefix='gurobi',
                     save_results=True,
                     save_log=False):
        """Solve with the Gurobi MILP (scenario2/gurobi.py) and save the result.

        time_limit, gap_limit, seed, threads, add_optional_cuts and verbose are passed to
        gurobi.solve_gurobi (see its docstring).
        If save_results is True, the solution is saved with save_solution_csv.
        If save_log is True, the log summary of the run is saved (one row, overwritten) in
        <results folder>/scenario2/<results_fname_prefix>_log_summary_instance_<k>.csv,
        also when no solution was found.
        Both files go in the local results folder if test_mode, else in the shared one.

        Returns None if no solution was found, else a dict with
        "solution" (DataFrame i, j, q), "objective_value" (g of CO2), "optimality_gap"
        and "log_summary" (dict with the essential information of the Gurobi log).
        """
        solution, meta, log_summary = gurobi.solve_gurobi(self,
                                                          time_limit=time_limit,
                                                          gap_limit=gap_limit,
                                                          seed=seed,
                                                          threads=threads,
                                                          add_optional_cuts=add_optional_cuts,
                                                          verbose=verbose)

        if save_results:
            path = self.save_solution_csv(solution, meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        if save_log:
            destination_folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
            results_dir = f"{destination_folder}/scenario2"
            os.makedirs(results_dir, exist_ok=True)
            path = f"{results_dir}/{results_fname_prefix}_log_summary_instance_{self.instance}.csv"
            pd.DataFrame([log_summary]).to_csv(path, index=False)
            if verbose:
                print(f"Log summary saved to {path}")

        if solution is None:
            return None
        return {
            "solution": solution,
            "fpath": path if save_results else None,
            "objective_value": meta["obj_val_g"],
            "optimality_gap": meta["mip_gap"],
            "log_summary": log_summary,
        }

    def solve_sa(self,
                 tau=0.99,
                 T_end=0.1,
                 LevelLoop=5000,
                 operators=("swap", "relocation", "2-opt"),
                 omega=1000,
                 method='flower',
                 seed=23,
                 verbose=False,
                 test_mode=True,
                 results_fname_prefix='sa',
                 save_results=True):
        """Solve with the SMSA of Xiao et al. 2012 (scenario2/simulated_annealing.py) and save the result.

        Default parameters are the ones of the paper (tau, T_end, LevelLoop).
        Returns a dict with "solution" (DataFrame i, j, q), "objective_value" (g of CO2) and "meta".
        """
        solution, meta = simulated_annealing.solve_sa(self, tau, T_end, LevelLoop, list(operators),
                                                      omega, method, seed, verbose)

        if save_results:
            path = self.save_solution_csv(solution, meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        return {
            "solution": solution,
            "objective_value": meta["obj_val_g"],
            "meta": meta,
        }

    def solve_clarke_wright(self,
                            verbose=False,
                            test_mode=True,
                            results_fname_prefix='clarke_wright',
                            save_results=True):
        """Solve with Clarke and Wright (scenario2/clarke_wright.py) and save the result.

        Returns a dict with "solution" (DataFrame i, j, q), "fpath" (path of the CSV, None if not saved),
        "objective_value" (g of CO2) and "meta".
        """
        solution, meta = clarke_wright.solve_clarke_wright(self)

        path = None
        if save_results:
            path = self.save_solution_csv(solution, meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        return {
            "solution": solution,
            "fpath": path,
            "objective_value": meta["obj_val_g"],
            "meta": meta,
        }

    def read_solution(self, path):
        df = pd.read_csv(path, comment="#")

        # Read the "# key: value" metadata lines at the top of the file
        meta = {}
        with open(path) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                key, _, value = line[1:].partition(":")
                meta[key.strip()] = value.strip()

        return meta, df

    def plot_trips_scenario2(self,
                             csv_path,
                             solution_method,
                             save_fig=True,
                             show_fig=True):
        """Plot a scenario 2 solution read from a CSV file as an interactive Plotly map.

        The solution is split into trips of different colours (depot -> clients -> depot).
        Hovering over a node shows the load on the arc that leaves it.
        The title shows the instance number and the solution method, and the
        subtitle lists every metadata entry found at the top of the CSV file,
        whatever its keys are, so the function works for any solution method.

        Instances with more than 500 clients (11 and 12) are drawn in a simpler way: small points, no arrows,
        and the first and last arc of each trip (from and to the depot) almost transparent.

        Expected CSV format (as written by ``save_solution_csv`` for every method):

        * Optional metadata lines at the top, each of the form ``# key: value``
          (e.g. ``# runtime: 3.13``, ``# mip_gap: 0.04``).
        * Then a header row ``i,j,q`` followed by one row per arc used in the
          solution: ``i`` is the start node, ``j`` the end node (0 = depot,
          1..n = clients, in the order of ``self.clients``) and ``q`` the load
          carried on the arc in tonnes.

        Args:
            csv_path: Path to the solution CSV file.
            solution_method: Name of the method that produced the solution,
                shown in the title (e.g. "Gurobi").
            save_fig: If True, save the plot as HTML next to the CSV file
                (same name, ``.html`` extension).
            show_fig: If True, open the plot.
        """
        def split_trips(df, depot=0):
            succ = defaultdict(list)
            for i, j in zip(df["i"], df["j"]):
                succ[i].append(j)

            trips = []
            while succ[depot]:
                trip = [depot]
                node = succ[depot].pop()
                while node != depot:
                    trip.append(node)
                    node = succ[node].pop()
                trip.append(depot)
                trips.append(trip)
            return trips
        
        coords = np.asarray([self.depot] + [c.location for c in self.clients])
        meta, df = self.read_solution(csv_path)

        def _fmt(value):
            # Round numbers for readability, leave anything else as text
            try:
                x = float(value)
            except ValueError:
                return value
            if x.is_integer():
                return f"{int(x):,}"
            return f"{x:,.4f}".rstrip("0")

        # Show all metadata in the subtitle, a few entries per line
        items = [f"{k}: {_fmt(v)}" for k, v in meta.items()]
        per_line = 4
        lines = [" | ".join(items[k:k + per_line]) for k in range(0, len(items), per_line)]
        info = "<br>".join(lines)
        load = {(i, j): q for i, j, q in zip(df["i"], df["j"], df["q"])}

        # Plotly default colours, so each trip's line and arrows share a colour
        palette = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
                   "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]

        trips = split_trips(df)
        large = self.n_clients() > 500
        if large:
            # sort the trips by their angle around the depot, so neighbouring trips have different colours
            def trip_angle(trip):
                centre = coords[trip[1:-1]].mean(axis=0) - coords[0]
                return np.arctan2(centre[1], centre[0])
            trips.sort(key=trip_angle)

        fig = go.Figure()
        for t, trip in enumerate(trips, start=1):
            color = palette[(t - 1) % len(palette)]
            group = f"trip {t}"

            if large:
                clients = trip[1:-1]
                # None breaks the line between the first and the last arc
                fig.add_trace(go.Scatter(
                    x=[coords[0, 0], coords[clients[0], 0], None, coords[clients[-1], 0], coords[0, 0]],
                    y=[coords[0, 1], coords[clients[0], 1], None, coords[clients[-1], 1], coords[0, 1]],
                    mode="lines", legendgroup=group, showlegend=False,
                    line=dict(color=color, width=1), opacity=0.15, hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=coords[clients, 0], y=coords[clients, 1],
                    mode="lines+markers", name=group, legendgroup=group,
                    line=dict(color=color, width=1.5),
                    marker=dict(size=4, color=color),
                    text=[f"{group}, node {n}" for n in clients],
                    customdata=[load.get((a, b), 0) for a, b in zip(clients, trip[2:])],
                    hovertemplate="%{text}<br>load on next arc: %{customdata}<extra></extra>",
                ))
                continue

            fig.add_trace(go.Scatter(
                x=coords[trip, 0], y=coords[trip, 1],
                mode="lines+markers", name=group, legendgroup=group,
                line=dict(color=color),
                marker=dict(size=11, color=color),
                text=[f"node {n}" for n in trip],
                customdata=[load.get((a, b), 0) for a, b in zip(trip, trip[1:] + [trip[-1]])],
                hovertemplate="%{text}<br>load on next arc: %{customdata}<extra></extra>",
            ))

            # Direction arrows at the midpoint of each arc of the trip
            start = coords[trip[:-1]]
            end = coords[trip[1:]]
            mid = (start + end) / 2
            delta = end - start
            # Plotly marker angle: degrees clockwise from "up"
            angles = np.degrees(np.arctan2(delta[:, 0], delta[:, 1]))

            fig.add_trace(go.Scatter(
                x=mid[:, 0], y=mid[:, 1],
                mode="markers", legendgroup=group, showlegend=False,
                marker=dict(symbol="arrow", size=12, angle=angles, color=color),
                hoverinfo="skip",
            ))

        fig.add_trace(go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="markers",
                                marker=dict(size=14, symbol="square", color="black"),
                                name="depot"))
        fig.update_layout(
            title=dict(text=f"Instance {self.instance}. Solution method: {solution_method}",
                       subtitle=dict(text=info)),
            margin=dict(t=80 + 20 * len(lines)),  # room for a subtitle of any length
            yaxis_scaleanchor="x")
        if large:
            fig.update_layout(height=1000, template="plotly_white")

        if save_fig:
            fig.write_html(csv_path.replace('.csv', '.html'))
        if show_fig:
            fig.show()
        return

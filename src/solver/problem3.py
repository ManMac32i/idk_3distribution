import numpy as np
import os
import io
import json
import time
import pandas as pd
import plotly.graph_objects as go
from collections import defaultdict

from ..problem import Problem
from .scenario3 import apply_clarke_wright_modified, assign_closest_refrigerator, calculate_emissions, get_arcs_from_routes, simulated_annealing as sa
from ..helpers.configuration import RESULTS_FOLDERS, HM_PER_KM, BIKE_MAX_DEMAND, BIKE_MAX_ROUND_TRIP, VEHICLE_WEIGHTS
from ..helpers.string_model import string_to_routes


class Problem3(Problem):
    # Section titles of the scenario 3 solution CSV (written by save_solution_csv, read by plot_trips_scenario3)
    REFRIGERATORS_SECTION_TITLE = "--- ASSIGNED REFRIGERATORS (refrigerator_label: [client indices]) ---"
    ROUTING_SECTION_TITLE = "--- TRUCK ROUTING SOLUTION ---"

    def __init__(self, instance, include_tare, include_build):
        super().__init__(instance, include_tare, include_build)
        self.candidates_coords_fpath = None
        self.candidates_coords = None

    def save_candidates_txt(self,
                            candidates,
                            method_name,
                            meta,
                            test_mode=True):
        """Save the candidate refrigerator sites in a text file (rows x_hm,y_hm) that load_candidates can read.

        The depot must not be in candidates: load_candidates adds it.

        Args:
            candidates: numpy array (k, 2) in hm, output of grid_candidates or kmeans_candidates.
            method_name: "grid" or "kmeans".
            meta: dict of the arguments used to generate the candidates, written in the file name
                (grid: size_km; kmeans: quantiles_low, quantiles_high, weighted, add_additional,
                only_bike_clients, n_init, seed).
            test_mode: if True save in the local results folder, else in the shared one.

        The file is <results folder>/scenario3/candidates/<method_name>_instance<k>_<parameters>.txt,
        e.g. grid_instance1_sizekm1.txt. Returns the path of the file.
        """
        if method_name == "grid":
            fname = f'grid_instance{self.instance}_sizekm{meta["size_km"]}.txt'
        elif method_name == "kmeans":
            fname = (f'kmeans_instance{self.instance}'
                     + f'_ql{"_".join(map(str, meta["quantiles_low"]))}'
                     + f'_qh{"_".join(map(str, meta["quantiles_high"]))}'
                     + ('_w' if meta["weighted"] else '')
                     + ('_add' if meta["add_additional"] else '')
                     + ('_onlyBike' if meta["only_bike_clients"] else '')
                     + f'_init{meta["n_init"]}'
                     + f'_seed{meta["seed"]}'
                     + '.txt')
        else:
            raise ValueError(f"Method {method_name} not supported.")

        destination_folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
        results_dir = f"{destination_folder}/scenario3/candidates"
        os.makedirs(results_dir, exist_ok=True)
        path = f"{results_dir}/{fname}"

        np.savetxt(path, candidates, delimiter=",")
        return path

    def load_candidates(self, candidates_coords_fpath):
        """Load a candidates file (rows x_hm,y_hm) and add the depot of this instance as row 0.

        Every scenario 3 function treats row 0 as the depot. The file must not contain the depot (see
        save_candidates_txt) and must be of this instance: neither of the two is checked.
        The candidates (depot included) and the path of the file are stored in self (the simulated annealing reads
        them from there) and the candidates are also returned.
        """
        candidates_coords = np.loadtxt(candidates_coords_fpath, delimiter=",", ndmin=2)
        candidates_coords = np.append([self.coords_hm[0]], candidates_coords, axis=0)
        self.candidates_coords_fpath = candidates_coords_fpath
        self.candidates_coords = candidates_coords
        return candidates_coords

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

    def solve_sa_separate(self,
                          n_global_iterations=3,
                          tau_location=0.95,
                          tau_routing=0.9,
                          T_end_location=0.1,
                          T_end_routing=0.1,
                          LevelLoop_location=1000,
                          LevelLoop_routing=500,
                          operators_location=("exchange_status", "eliminate", "add"),
                          operators_routing=("swap", "relocation", "2-opt"),
                          omega_location=1000,
                          omega_routing=1000,
                          initial_method='clarke_wright_closest_refrigerator',
                          starting_seed=23,
                          verbose=False,
                          test_mode=True,
                          results_fname_prefix='sa_separated',
                          save_results=True):
        """Solve with the simulated annealing, with location and routing in two separate loops.

        Each global iteration runs a location SMSA (which refrigerators are open) and then a routing SMSA (order of
        the visits), each one starting from the best solution of the previous one. load_candidates must be called before.

        Args:
            n_global_iterations: number of times the two loops are repeated.
            tau_*, T_end_*, LevelLoop_*, operators_*, omega_*: parameters of each loop, see solve_sa in
                scenario3/simulated_annealing.py.
            initial_method: name of the initial solution, one of INITIAL_SOLUTION_METHODS.
            starting_seed: seed of the first global iteration, increased by 1 at each iteration.
            save_results: if True save and plot the solution after every loop (see save_sa_step), and save the final
                one in <results_fname_prefix>_instance_<k>.csv.

        Returns a dict with "solution" ([routing_string, assigned_refrigerators]), "objective_value" (g of CO2) and
        "meta": the parameters and results of the last location and routing loops (suffixes _location and _routing)
        and "runtime", the seconds of all the iterations (saving and plots included).
        """

        assert n_global_iterations >= 1, "n_global_iterations must be >= 1"

        start = time.time()
        S_best = sa.INITIAL_SOLUTION_METHODS[initial_method](self)
        for i in range(n_global_iterations):
            seed = starting_seed + i
            S_best, meta_location = sa.solve_sa(self, S_best, tau_location, T_end_location, LevelLoop_location,
                                                operators_location, omega_location, seed, verbose=verbose)
            if save_results:
                meta_location['initial_solution_method'] = initial_method
                path = self.save_sa_step(S_best, i + 1, "1_location", results_fname_prefix, test_mode, verbose)
                self.plot_trips_scenario3(path, solution_method='sa')

            S_best, meta_routing = sa.solve_sa(self, S_best, tau_routing, T_end_routing, LevelLoop_routing,
                                               operators_routing, omega_routing, seed, verbose=verbose)
            if save_results:
                meta_routing['initial_solution_method'] = initial_method
                path = self.save_sa_step(S_best, i + 1, "2_routing", results_fname_prefix, test_mode, verbose)
                self.plot_trips_scenario3(path, solution_method='sa')
        end = time.time()

        meta_location = {f'{k}_location': v for k, v in meta_location.items()}
        meta_routing = {f'{k}_routing': v for k, v in meta_routing.items()}
        meta = {"candidates_refrigerators_fpath": self.candidates_coords_fpath,
                **meta_location,
                **meta_routing,
                "runtime": round(end - start,2)}
        if save_results:
            path = self.save_solution_csv(sa.string_to_arcs(self, S_best), S_best[1], meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        return {
            "solution": S_best,
            "objective_value": meta["obj_val_g_routing"],
            "meta": meta,
        }

    def save_sa_step(self, S, global_iteration, phase, results_fname_prefix='sa', test_mode=True, verbose=False):
        """Save the solution S = [routing_string, assigned_refrigerators] found by one phase of solve_sa_separate,
        or the initial solution of solve_sa_joint (global_iteration 0, phase "0_initial").

        The file can be read by plot_trips_scenario3 and is called
        <prefix>_iter<global_iteration>_<phase>_instance_<k>.csv, e.g. sa_separated_iter01_1_location_instance_1.csv.
        Returns the path of the file.
        """
        routing_string, assigned_refrigerators = S
        refrigerators_demand = sa.get_refrigerators_demand(self, assigned_refrigerators)
        routes = [r[1:-1] for r in string_to_routes(routing_string)]
        meta = {"candidates_refrigerators_fpath": self.candidates_coords_fpath,
                "objective_value": calculate_emissions(self, self.candidates_coords, assigned_refrigerators,
                                                       refrigerators_demand, routes),
                "global_iteration": global_iteration,
                "phase": phase,
                "open_refrigerators": len(np.unique(routing_string[routing_string != 0]))}
        path = self.save_solution_csv(sa.string_to_arcs(self, S), assigned_refrigerators, meta,
                                      f"{results_fname_prefix}_iter{global_iteration:02d}_{phase}", test_mode)
        if verbose:
            print(f"Results saved to {path}")
        return path

    def solve_sa_joint(self,
                       tau=0.99,
                       T_end=0.1,
                       LevelLoop=5000,
                       operators=("exchange_status", "eliminate", "add", "swap", "relocation", "2-opt"),
                       omega=1000,
                       initial_method='clarke_wright_closest_refrigerator',
                       seed=23,
                       verbose=False,
                       test_mode=True,
                       results_fname_prefix='sa_joint',
                       save_results=True):
        """Solve with the simulated annealing, with location and routing moves in the same loop.

        load_candidates must be called before.

        Args:
            tau, T_end, LevelLoop, operators, omega, seed: parameters of the loop, see solve_sa in
                scenario3/simulated_annealing.py.
            initial_method: name of the initial solution, one of INITIAL_SOLUTION_METHODS.
            save_results: if True save the initial solution (see save_sa_step) and the final one, in
                <results_fname_prefix>_instance_<k>.csv.

        Returns a dict with "solution" ([routing_string, assigned_refrigerators]), "fpath" (file of the final
        solution, None if not saved), "objective_value" (g of CO2) and "meta" (parameters and results of the loop).
        """

        S_best = sa.INITIAL_SOLUTION_METHODS[initial_method](self)
        if save_results:
            initial_fpath = self.save_sa_step(S_best, 0, "0_initial", results_fname_prefix, test_mode, verbose)

        S_best, meta = sa.solve_sa(self, S_best, tau, T_end, LevelLoop, operators, omega, seed, verbose=verbose)

        meta['initial_solution_method'] = initial_method
        meta['candidates_refrigerators_fpath'] = self.candidates_coords_fpath

        if save_results:
            path = self.save_solution_csv(sa.string_to_arcs(self, S_best), S_best[1], meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        return {
            "solution": S_best,
            "fpath": path if save_results else None,
            "initial_fpath": initial_fpath if save_results else None,
            "objective_value": meta["obj_val_g"],
            "meta": meta,
        }

    def save_solution_csv(self,
                          truck_routing_solution,
                          assigned_refrigerators,
                          meta,
                          method_name,
                          test_mode=True):
        """Save a scenario 3 solution (client -> refrigerator assignment + truck routing) to a CSV file.

        Format:

        * one ``# key: value`` line for include_tare and include_build of this problem, for truck_tare_kg and
          car_tare_kg (empty vehicle weights in configuration.py) and per entry of ``meta``;
        * the title line ``REFRIGERATORS_SECTION_TITLE``, then one line per refrigerator used,
          ``refrigerator_label: [client indices]`` (e.g. ``5: [0, 2, 4]``).
          refrigerator_label = row of the array returned by load_candidates (0 = depot, k = k-th row of the
          candidates file, counting from 1);
          client index = position in ``self.clients`` (0-based, i.e. node label - 1);
        * the title line ``ROUTING_SECTION_TITLE``, then a header row ``i,j,q`` and one row
          per arc of the truck routes (i, j = refrigerator labels, q = load on the arc in kg).

        A section whose input is None is left out.

        Args:
            truck_routing_solution: arcs of the truck routes, as returned by
                apply_clarke_wright_modified (array of rows [i, j, q]) or as a DataFrame with columns i, j, q.
            assigned_refrigerators: 1d array of length n_clients with the refrigerator label of each
                client, as returned by assign_closest_refrigerator.
            meta: dict written as ``# key: value`` lines.
            method_name: prefix of the file name.
            test_mode: if True save in the local results folder, else in the shared one.

        The file is ``<results folder>/scenario3/<method_name>_instance_<k>.csv``.
        Returns the path of the file.
        """
        destination_folder = RESULTS_FOLDERS["local"] if test_mode else RESULTS_FOLDERS["shared"]
        results_dir = f"{destination_folder}/scenario3"
        os.makedirs(results_dir, exist_ok=True)
        path = f"{results_dir}/{method_name}_instance_{self.instance}.csv"

        meta = {"include_tare": self.include_tare,
                "include_build": self.include_build,
                "truck_tare_kg": VEHICLE_WEIGHTS["truck"],
                "car_tare_kg": VEHICLE_WEIGHTS["car"],
                **meta}

        with open(path, "w") as f:
            for k, v in meta.items():
                f.write(f"# {k}: {v}\n")

            if assigned_refrigerators is not None:
                # group the clients by refrigerator: refrigerator_label: [client0, client2, ...]
                assigned_refrigerators = np.asarray(assigned_refrigerators, dtype=int)
                f.write(f"{self.REFRIGERATORS_SECTION_TITLE}\n")
                for refrigerator in np.unique(assigned_refrigerators):
                    clients = np.flatnonzero(assigned_refrigerators == refrigerator).tolist()
                    f.write(f"{int(refrigerator)}: {clients}\n")

            if truck_routing_solution is not None:
                if not isinstance(truck_routing_solution, pd.DataFrame):
                    truck_routing_solution = pd.DataFrame(np.asarray(truck_routing_solution).reshape(-1, 3),
                                                          columns=["i", "j", "q"])
                truck_routing_solution = truck_routing_solution.astype({"i": int, "j": int})
                f.write(f"{self.ROUTING_SECTION_TITLE}\n")
                truck_routing_solution.to_csv(f, index=False, lineterminator="\n")  # avoid blank lines on Windows
        return path


    def get_clarke_wright_sol(self,
                              candidates_coords_fpath,
                              save_results,
                              results_fname_prefix='clarke_wright',
                              verbose=False,
                              test_mode=True
                              ):
        candidates_coords = self.load_candidates(candidates_coords_fpath)
        assigned_refrigerators, refrigerators_demand = assign_closest_refrigerator(self, candidates_coords)
        truck_routes, truck_qties = apply_clarke_wright_modified(candidates_coords, refrigerators_demand, self.capacity,
                                                                  self.include_tare, self.include_build)

        meta = {"candidates_refrigerators_fpath": candidates_coords_fpath,
                "objective_value": calculate_emissions(self,
                                                       candidates_coords,
                                                       assigned_refrigerators,
                                                       refrigerators_demand,
                                                       truck_routes)
                }
        solution_arcs_format = get_arcs_from_routes(truck_routes, truck_qties)

        if save_results:
            path = self.save_solution_csv(solution_arcs_format, assigned_refrigerators, meta, results_fname_prefix, test_mode)
            if verbose:
                print(f"Results saved to {path}")

        return {
            "truck_routing_solution": solution_arcs_format,
            "assigned_refrigerators": assigned_refrigerators,
            "objective_value": meta["objective_value"],
            "filepath": path if save_results else None
        }

    def read_solution(self, path):
        # split the file into metadata, refrigerators section and routing section
        meta, assigned, routing_lines = {}, {}, []
        section = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line == self.REFRIGERATORS_SECTION_TITLE:
                    section = "refrigerators"
                elif line == self.ROUTING_SECTION_TITLE:
                    section = "routing"
                elif section is None and line.startswith("#"):
                    key, _, value = line[1:].partition(":")
                    meta[key.strip()] = value.strip()
                elif section == "refrigerators":
                    label, _, clients = line.partition(":")
                    assigned[int(label)] = json.loads(clients)
                elif section == "routing":
                    routing_lines.append(line)
        if routing_lines:
            routing = pd.read_csv(io.StringIO("\n".join(routing_lines)))
        else:
            routing = pd.DataFrame(columns=["i", "j", "q"])
        return meta, assigned, routing

    def plot_trips_scenario3(self,
                             csv_path,
                             solution_method,
                             save_fig=True,
                             show_fig=True):
        """Plot a scenario 3 solution read from a CSV file as an interactive Plotly map.

        * Truck part (as in plot_trips_scenario2): the truck routing solution is split into
          trips of different colours (depot -> refrigerators -> depot), with arrows for the
          direction. Hovering over a node shows the load on the arc that leaves it.
        * Client part: one arc from each client to its assigned refrigerator, coloured by the
          vehicle the client uses (car or bike, same rule as calculate_emissions: bike only if
          demand <= BIKE_MAX_DEMAND and round trip <= BIKE_MAX_ROUND_TRIP).
          Hovering over a client shows its demand, refrigerator, distance and vehicle.
        * Candidate refrigerators not used by the solution are shown as faint crosses.

        The title shows the instance number and the solution method, and the subtitle lists
        every metadata entry found at the top of the CSV file.

        Expected CSV format: the one written by ``save_solution_csv``. The metadata must contain
        ``candidates_refrigerators_fpath``, the candidates file (read with load_candidates, so label k is its
        k-th row counting from 1 and 0 is the depot).

        Args:
            csv_path: Path to the solution CSV file.
            solution_method: Name of the method that produced the solution, shown in the title.
            save_fig: If True, save the plot as HTML next to the CSV file (same name, ``.html`` extension).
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

        def _fmt(value):
            # Round numbers for readability, leave anything else as text
            try:
                x = float(value)
            except ValueError:
                return value
            if x.is_integer():
                return f"{int(x):,}"
            return f"{x:,.4f}".rstrip("0")

        meta, assigned, df = self.read_solution(csv_path)
        if "candidates_refrigerators_fpath" not in meta:
            raise ValueError(f"{csv_path} has no '# candidates_refrigerators_fpath: ...' metadata line")
        candidates = self.load_candidates(meta["candidates_refrigerators_fpath"])

        # refrigerator of each client and vehicle used to reach it
        client_coords = self.coords_hm[1:]
        client_demands = self.demands_kg[1:]
        client_refrigerator = np.full(len(client_coords), -1)
        for refrigerator, clients in assigned.items():
            client_refrigerator[clients] = refrigerator
        if (client_refrigerator < 0).any():
            raise ValueError(f"clients without refrigerator in {csv_path}: "
                             f"{np.flatnonzero(client_refrigerator < 0).tolist()}")
        client_distances = np.linalg.norm(client_coords - candidates[client_refrigerator], axis=1) / HM_PER_KM
        uses_car = (client_distances > BIKE_MAX_ROUND_TRIP / 2) | (client_demands > BIKE_MAX_DEMAND)

        # Show all metadata in the subtitle, a few entries per line
        items = [f"{k}: {_fmt(v)}" for k, v in meta.items()]
        per_line = 4
        lines = [" | ".join(items[k:k + per_line]) for k in range(0, len(items), per_line)]
        info = "<br>".join(lines)
        load = {(i, j): q for i, j, q in zip(df["i"], df["j"], df["q"])}

        # Plotly default colours, so each trip's line and arrows share a colour
        palette = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
                   "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
        # client arcs: colours outside the trip palette, plus a different dash
        vehicle_styles = {"car": dict(color="#8C564B", dash="dash"),
                          "bike": dict(color="#2CA02C", dash="dot")}

        fig = go.Figure()

        # Candidate refrigerators not used by the solution (row 0 is the depot)
        used = set(assigned) | set(df["i"]) | set(df["j"])
        unused = [k for k in range(1, len(candidates)) if k not in used]
        fig.add_trace(go.Scatter(
            x=candidates[unused, 0], y=candidates[unused, 1],
            mode="markers", name="unused candidates",
            marker=dict(symbol="x", size=6, color="lightgray"),
            text=[f"candidate {k}" for k in unused],
            hovertemplate="%{text}<extra></extra>",
        ))

        # Client -> refrigerator arcs, one trace per vehicle (arcs separated by gaps)
        for vehicle, mask in (("car", uses_car), ("bike", ~uses_car)):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            style = vehicle_styles[vehicle]
            group = f"clients by {vehicle}"
            start = client_coords[idx]
            end = candidates[client_refrigerator[idx]]
            gap = np.full(len(idx), np.nan)

            fig.add_trace(go.Scatter(
                x=np.column_stack([start[:, 0], end[:, 0], gap]).ravel(),
                y=np.column_stack([start[:, 1], end[:, 1], gap]).ravel(),
                mode="lines", name=group, legendgroup=group,
                line=dict(color=style["color"], dash=style["dash"], width=1.5),
                hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=start[:, 0], y=start[:, 1],
                mode="markers", legendgroup=group, showlegend=False,
                marker=dict(size=8, color=style["color"]),
                text=[f"client {c} (node {c + 1})<br>demand: {client_demands[c]:,.0f} kg"
                      f"<br>refrigerator: {client_refrigerator[c]}"
                      f"<br>distance: {client_distances[c]:.2f} km<br>vehicle: {vehicle}" for c in idx],
                hovertemplate="%{text}<extra></extra>",
            ))

        # Truck trips: depot -> refrigerators -> depot
        for t, trip in enumerate(split_trips(df), start=1):
            color = palette[(t - 1) % len(palette)]
            group = f"truck trip {t}"

            fig.add_trace(go.Scatter(
                x=candidates[trip, 0], y=candidates[trip, 1],
                mode="lines+markers", name=group, legendgroup=group,
                line=dict(color=color),
                marker=dict(size=11, color=color, symbol="diamond"),
                text=["depot" if n == 0 else f"refrigerator {n}" for n in trip],
                customdata=[load.get((a, b), 0) for a, b in zip(trip, trip[1:] + [trip[-1]])],
                hovertemplate="%{text}<br>load on next arc: %{customdata} kg<extra></extra>",
            ))

            # Direction arrows at the midpoint of each arc of the trip
            start = candidates[trip[:-1]]
            end = candidates[trip[1:]]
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

        fig.add_trace(go.Scatter(x=[self.coords_hm[0, 0]], y=[self.coords_hm[0, 1]], mode="markers",
                                 marker=dict(size=14, symbol="square", color="black"),
                                 name="depot"))
        fig.update_layout(
            title=dict(text=f"Instance {self.instance}. Solution method: {solution_method}",
                       subtitle=dict(text=info)),
            margin=dict(t=80 + 20 * len(lines)),  # room for a subtitle of any length
            yaxis_scaleanchor="x")

        if save_fig:
            fig.write_html(csv_path.replace('.csv', '.html'))
        if show_fig:
            fig.show()
        return
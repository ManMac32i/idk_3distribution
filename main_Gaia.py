import os
import time
import pandas as pd
import numpy as np

from src import Problem1, Problem2, Problem3
from src.solver.scenario3.candidates_grid import grid_candidates
from src.solver.scenario3.candidates_kmeans import kmeans_candidates
from experiments import benchmark_gurobi, pipeline_scenarios_comparison

if __name__ == '__main__':
    pipeline_scenarios_comparison()
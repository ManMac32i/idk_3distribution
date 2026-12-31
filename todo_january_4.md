# TODO for January 4: preliminary report

Based on the report draft of Dec 28 and the repo at commit `1f332f7` (Dec 27).

- **(must)** = needed for January 4. **(optional)** = only if there is time, otherwise January 24.
- `D` = decision, `C` = code, `R` = report. ⚠️ = this task is linked to another one: see the [link table](#4-if-this-changes-update-that).

**Order of work:** decisions → fix the code → run everything once → freeze the numbers → fill the tables → write the comments and conclusions.
The text on models and methods does not depend on the numbers, so it can start now.

---
# INSTRUCTIONS

- when you start working on something write it before the task as:
      [name] task descriprion
- when a task is completed mark it as done using ~~
      ~~this task is completed~~
---
## 1. Decisions to take first

Every number in the report depends on these. Do not start long runs before they are closed.

- ~~[ ] **D1. Empty weight (tare)** ⚠️ The code has **100 kg** for both truck and car, the report has **10,000 kg** and **2,000 kg**. Which values?~~
- ~~[ ] **D2. Truck construction emissions** ⚠️ The subject lists them in the base case. The Scenario 2 and 3 results include them, the report tables say "without building emissions". Include them or not?~~
- ~~[ ] **D3. Truck lifespan** ⚠️ 1,000,000 km, marked "check values" in the code. Confirm it and find a source. It only matters if D2 = include.~~
- [ ] **D4. Grid cell size** ⚠️ The report says 3 km by default, the saved results use **1 km**. Which one we want to use?
- [ ] **D5. Instances 11 and 12 in Scenario 2** ⚠️ Gurobi finds no solution in one hour. Use a heuristic, or leave them blank and explain why?

---

## 2. Code

### Blocking
-~~ [ ] **C1. (must) Fix the import error on `main`.** Since commit `1f332f7`, `import src` fails, so no script runs: `scenario3/__init__.py` imports `solve_conic`, but `conic_gurobi.py` now defines `solve_gurobi`.~~
- [ ] **C2. (must) Set the final parameters** in `src/helpers/configuration.py` (D1, D3) and remove the two "Todo" notes. ⚠️

### Results
- ~~[ ] **C3. (must) Scenario 1:** recompute the 12 instances if D1 changes the car tare (takes seconds).~~ ⚠️
- [ ] **C4. (must) Scenario 2, Gurobi:** results exist for instances 1-10 with tare 100 kg and construction included. Rerun if D1, D2 or D3 changes them. ⚠️
- ~~ [ ] **C5. (must) Scenario 2, simulated annealing:** the only saved run is instance 5, with the old 10,000 kg tare. Run it with the final parameters on a few small instances, at least 1 and 5. ⚠️~~
- [ ] **C6. (must if D5 = heuristic) Scenario 2, instances 11 and 12:** the Clarke-Wright code of Scenario 3 can be reused. In a test it solved instance 11 in about 3.5 minutes; instance 12 is slower and not confirmed. ⚠️
- [ ] **C7. (must) Scenario 3, Clarke-Wright and simulated annealing:** results exist for all 12 instances (grid 1 km, tare 100 kg, construction included). Rerun if D1-D4 change them. **Simulated annealing takes about 4.3 hours in total**, almost all for 11 and 12. ⚠️
- [ ] **C8. (must) Comparison table:** rerun `experiments/scenarios_comparison_analysis.py` last. Result folders are hardcoded there (`truckTare_100`, `levelLoop_500`), and new results are saved one level above, so move the files or change the paths. ⚠️
- [ ] **C9. (must) Figure:** export the routes of instance 5 as an image. The code only saves HTML. ⚠️

### Scenario 3 exact model
For January 4 the report can describe the model without results.
- [ ] **C10. (optional) Make it run.** It is not connected to `Problem3` yet: it needs `compute_distance_matrix()` (depot, clients, candidate sites) and `problem.candidates`, which do not exist. With construction emissions on it also stops, because cars have no lifespan.
- [ ] **C11. (optional) Move it** from `conic_gurobi.py` to `location_routing_gurobi.py`, which is still empty. It uses candidate sites, so it is not the conic model. ⚠️
- [ ] **C12. (must before comparing it with the heuristics) Use the same rules in both.** ⚠️
  - Refrigerator emissions: the exact model counts only goods stored in refrigerators, the heuristics count all goods, including those collected at the depot.
  - Client assignment: the exact model always uses the nearest open point, the heuristics use the nearest one with enough truck capacity left.
- [ ] **C13. (optional) Run instances 3 and 5**, the smallest ones.

### Other
- [ ] **C14. (optional)** Scenario 3 with k-means candidates. The old results were deleted because the tare was wrong. ⚠️
- ~~[ ] **C15. (optional)** Add `scikit-learn` to `requirements.txt`: the k-means code needs it.~~
- [ ] **C16. (optional)** Update the Gurobi reference values written in `experiments/scenario2.py`: they use the 10,000 kg tare. ⚠️

---

## 3. Report

### Cover and Section 1: Introduction
- ~~[ ] **R1. (must)** Check the date on the cover and add Gaia's surname.~~
- ~~[ ] **R2. (must)** Context and objective (sources: README and subject).~~
- ~~[ ] **R3. (must)** The three schemes, one sentence each, maybe with a figure.~~
- ~~[ ] **R4. (must)** Outline of the report. Write it last.~~

### Section 2: Data and assumptions
- ~~[ ] **R5. (must)** Parameter table: final tare and lifespan, with a source (includes Ines's comment).~~ ⚠️ D1, D3
- [ ] ~~**R6. (must)** Fix the caption: it calls the tare "our own assumption", but the professor gave it to us.~~
- [ ] ~~**R7. (must)** State that construction of cars and bicycles is excluded, because it is optional in the subject.~~
- [ ] ~~**R8. (must)** State whether truck construction is in the base case.~~ ⚠️ D2

### Section 3: Scenario 1
- [ ] ~~**R9. (must)** Update the "With empty weight" column. The draft uses a 2,000 kg car. The "Without empty weight" column stays valid.~~ ⚠️ C3
- [ ] ~~**R10. (must)** Comment on the table: effect of the empty car, clients by bicycle.~~ ⚠️ R9

### Section 4: Scenario 2
- [ ] **R11. (must)** Differences with the paper: summarise `docs/smsa_scenario2.md`.
- [ ] **R12. (must)** Definition of "success" in the choice of the rule: the code no longer counts accepted moves that leave the cost unchanged. The report counts all accepted moves.
- ~~[ ] **R13. (must)** Results table: fill in all instances and replace the two existing rows, which use a 10,000 kg tare. Update the caption and the gap: the new runs stop at 1%, not 0%. ⚠️ C4, C5~~
- [ ] **R14. (must if C6 is done)** Describe Clarke-Wright as a third method for the large instances. ⚠️ C6
- [ ] **R15. (must)** Figure with the routes of instance 5. ⚠️ C9
- [ ] **R16. (optional)** Gurobi with and without the optional cuts. For January 4, remove the empty subsection.

### Section 5: Scenario 3 (the least advanced section)
- ~~[ ] **R17. (must)** Problem and objective: truck routes + refrigerators + client trips. State the assumptions: all deliveries in one day, and how clients are assigned.~~ ⚠️ C12
- [ ] **R18. (must)** Grid: correct the cell size and ~~check the sentence "the depot is always a candidate" (the code adds it when it loads the file).~~ ⚠️ D4
- ~~[ ] **R19. (must)** K-means candidates: describe the method. The draft says "not implemented yet", but the code exists.~~
- ~~[ ] **R20. (must)** Exact location-routing model (Section 5.3): sets, variables, objective, constraints. Take it from the code in `conic_gurobi.py`.~~ ⚠️ C11, C12
- [ ] **R21. (must)** Metaheuristic: Clarke-Wright, then simulated annealing with its location moves (move, close and open a refrigerator). Report its own parameters: 500 moves per level, not the 5000 of Scenario 2. The file named in the draft does not exist. ⚠️ C7
- [ ] **R22. (must)** Results: Clarke-Wright vs simulated annealing on the grid. Say that k-means and exact results will follow, if not ready. ⚠️ C7, C13, C14
- ~~[ ] **R23. (must)** Conic model (Section 5.4): not implemented. Remove it or present it as future work.~~

### Sections 6 and 7: Comparison and conclusions
- [ ] **R24. (must)** Fill in the comparison table and correct its caption ("without building emissions"). ⚠️ C8, D2
- [ ] **R25. (must)** Discussion: which scheme emits least, and on which type of instance. ⚠️ R24
- [ ] **R26. (must)** Short conclusions and next steps. ⚠️ R25
- [ ] **R27. (optional)** Sensitivity analysis. For January 4, list it as future work.
- [ ] **R28. (must)** References for the methods and parameters used. Only cited sources appear in the bibliography.

---

## 4. If this changes, update that

| If you change... | Redo in the code | Update in the report |
|---|---|---|
| **Truck tare** (D1) | C4, C5, C6, C7, C8, C9, C16 | R5, R13, R14, R15, R22, R24, R25, R26 |
| **Car tare** (D1) | C3, C7, C8 | R5, R9, R10, R22, R24, R25, R26 |
| **Truck construction on/off** (D2) | C4, C5, C6, C7, C8, C9 | R8, captions of R13 and R24, R15, R22, R25, R26 |
| **Truck lifespan** (D3), if construction is included | C4, C5, C6, C7, C8, C9 | R5, the value b = 15 g/km in Section 2.3, R13, R15, R22, R24, R25, R26 |
| **Grid cell size** (D4) | New candidate files, C7, C8 | R18, R22, R24, R25, R26 |
| **Heuristic for 11 and 12** (D5) | C6, C8 (the script only reads Gurobi files for Scenario 2) | R13, R14, R24, R25 |
| **Simulated annealing settings** | C5 or C7, then C8 | Parameters in Section 4 or R21, then R13 or R22, R24 |
| **Exact model rules or file** (C11, C12) | C7 if the heuristics change, C13 | R17, R20, R22 |
| **Any single result** | C8 | The scenario's own table **and** the comparison table, then the comments |

⚠️ **A new parameter means a new optimisation.** For Scenarios 2 and 3, do not just recompute the CO₂ of the old routes: the best routes also change.

⚠️ **Never mix old and new results in one table.** The draft mixes them today: its tables use 10,000 / 2,000 kg, the repo results use 100 / 100 kg. Instance 1, Scenario 1: 997.47 kg against 228.66 kg of CO₂.

---

## 5. Final consistency check before submitting

- [ ] Tare, lifespan and cell size are the same in `configuration.py`, in the result files and in the report.
- [ ] All three scenarios use the same tare, and the text says which construction emissions are included.
- [ ] Each scenario table matches the comparison table, instance by instance.
- [ ] Units: the result files are in **grams**, the report is in **kilograms**.
- [ ] Table captions match the options used (empty weight, construction emissions).
- [ ] Percentages in the discussion and conclusions come from the final table.
- [ ] No `TODO`, "not implemented yet" or empty subsection is left in the PDF.
- [ ] The final results are pushed to the repo, and everyone has read the final PDF.

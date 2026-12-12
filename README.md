<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![pymoo](https://img.shields.io/badge/pymoo-hypervolume-6f42c1)
![Runs](https://img.shields.io/badge/experiments-345%20runs-2ea44f)
![Data](https://img.shields.io/badge/data-100%25%20public-0a7cff)

# 🚛 Green Waste Collection Routing for Dammam, Al-Khobar and Dhahran

### Adaptive bio-inspired optimization of a multi-depot, multi-trip waste collection problem with load-dependent CO₂ emissions

**ISE 571 Heuristic Search Methods · KFUPM · Term 261 · Final Course Project · Group 12**
Salma Alsalem · Haneen AlQaboos

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salma-alsalem/ISE571-Green-Waste-Routing/blob/main/ISE571_Group12_GreenWasteRouting.ipynb)

[**Notebook**](ISE571_Group12_GreenWasteRouting.ipynb) · [**Interactive map**](https://salma-alsalem.github.io/ISE571-Green-Waste-Routing/maps/dammam_routes.html) · [**Open in Colab**](https://colab.research.google.com/github/salma-alsalem/ISE571-Green-Waste-Routing/blob/main/ISE571_Group12_GreenWasteRouting.ipynb)

<img src="figs/trucks_day.gif" width="560" alt="Animated trucks collecting waste in Dammam, Al-Khobar and Dhahran">

*One simulated working day of the cheapest plan: each colour is one truck; the marker turns from green (empty) to red (full) as it collects waste and resets after each landfill trip.*

</div>

<details>
<summary><b>Table of contents</b></summary>

1. [About the project](#-about-the-project)
2. [Key results](#-key-results)
3. [Pipeline](#-pipeline)
4. [Route maps](#-route-maps)
5. [Algorithms](#-algorithms)
6. [Project structure](#-project-structure)
7. [How to run](#-how-to-run)
8. [Data sources](#-data-sources)
9. [Roadmap](#-roadmap)

</details>

## 📌 About the project

Collecting municipal waste is the most expensive part of waste management, and heavy compactor trucks burn **57–141 L of diesel per 100 km depending on how full they are**. In the Eastern Province, trucks leave from several depots, make more than one trip per shift, and unload at a landfill about 43 km from the city centres. In January 2027, the region will also host **AFC Asian Cup** matches at the 47,000-seat Aramco Stadium in Al-Khobar.

We model this as a **bi-objective multi-depot, multi-trip, multi-facility capacitated VRP (M3CVRP)**:

| Objective | Formula | Unit |
|---|---|---|
| **Z1 — operating cost** | trucks × 600 + km × 1.2 + crew hours × 60 | SAR / day |
| **Z2 — CO₂ emissions** | Σ distance × fuel rate(load) × 2.32, fuel rate from 0.57 (empty) to 1.41 L/km (full) | kg / day |

The cheapest plan is not the greenest: a truck that drives the long haul to the landfill while full emits more than one that drives a little further while lighter. We solve the problem with **two bio-inspired algorithm families and their adaptive versions**, and return the full **Pareto front** of cost–CO₂ trade-offs.

## 🏆 Key results

| | L200 (Lan data, 200 sites) | | Dammam case (200 sites) | |
|---|---|---|---|---|
| **Algorithm** | **Hypervolume** | **Best cost (SAR)** | **Hypervolume** | **Best cost (SAR)** |
| NSGA-II | **0.740 ± 0.208** | **4,590** | **0.505 ± 0.232** | **14,911** |
| A-NSGA-II | 0.631 ± 0.096 | 4,596 | 0.463 ± 0.092 | 14,927 |
| ACS | 0.304 ± 0.042 | 4,621 | 0.231 ± 0.069 | 14,965 |
| A-ACS | 0.315 ± 0.096 | 4,621 | 0.133 ± 0.033 | 15,023 |
| A-ACS-r0 | 0.316 ± 0.078 | 4,621 | 0.142 ± 0.048 | 15,021 |

*Mean ± std. over 10 runs, 12,000 evaluations per run.*

- 🧬 **NSGA-II beats ACS** on every instance: 1.8–2.4× higher hypervolume, about twice as many Pareto plans, and 1.4–2.6× faster.
- ⚙️ **Adaptation helps when it pushes the search the way the problem needs.** The performance-triggered r₀ improves ACS by 27 % on L100 (p < 0.001), ρ(t) with β(t) by 27 % on L200 (p = 0.008), and every adaptive NSGA-II about **halves the run-to-run spread**. A **Q-learning** version (v4) learns the parameter without a hand-made rule and matches the vanilla versions on the Lan data.
- 🌱 **The cost–CO₂ trade-off:** on the Lan data, **+1.4 % cost gives −7.6 % CO₂**.
- ⚽ **Match day:** an Asian Cup match adds **+11 % cost and +16 % CO₂**, plus one truck and four extra landfill trips.

<p align="center"><img src="figs/fig_fronts.png" width="900" alt="Pareto fronts and hypervolume convergence"></p>

## 🔄 Pipeline

<p align="center"><img src="figs/pipeline.png" width="900" alt="Project pipeline"></p>

## 🗺️ Route maps

<p align="center"><img src="figs/routes_map.png" width="900" alt="Cheapest plan on a normal day and on a match day"></p>

👉 **[Open the interactive map](https://salma-alsalem.github.io/ISE571-Green-Waste-Routing/maps/dammam_routes.html)**. You can zoom into the real streets, switch between the cheapest, greenest and match-day plans, watch the animated route direction, and click any collection point or district.

## 🧠 Algorithms

| Algorithm | Inspiration | Adaptive mechanism |
|---|---|---|
| **NSGA-II** | evolution | — (fixed p<sub>c</sub>, p<sub>m</sub>) |
| **A-NSGA-II** | evolution | deterministic p<sub>m</sub>(t) decay + Rechenberg 1/5 success rule + self-adaptive step size of θ |
| **ACS** | ant foraging | — (fixed ρ, β, r₀) |
| **A-ACS** | ant foraging | exponential ρ(t) + linear β(t) + performance-triggered r₀ |
| **A-ACS-r0** | ant foraging | performance-triggered r₀ only (selected by ablation) |
| **QL-NSGA-II** | evolution | Q-learning agent chooses p<sub>m</sub> each generation (v4) |
| **QL-ACS** | ant foraging | Q-learning agent chooses r₀ each iteration (v4) |

All variants share:
- a **giant-tour decoder**: it uses the nearest depot, unloads at the landfill when the load reaches θ·Q, and respects the 8-h shift;
- an external Pareto archive;
- a 2-opt memetic step.

## 📁 Project structure

```
ISE571-Green-Waste-Routing
├── ISE571_Group12_GreenWasteRouting.ipynb   ← main notebook (run this)
├── wcvrp.py          instance, decoder, objectives Z1/Z2, feasibility check, 2-opt
├── algos.py          NSGA-II, A-NSGA-II, multi-objective ACS, A-ACS
├── dammam.py         Dammam case + match-day instance generator
├── viz.py            district maps, animated GIF, interactive folium map
├── exp.py            experiment runner (seeded)
├── analysis.py       hypervolume, statistics, figures
├── figures.py · make_viz.py · pipeline_fig.py · timing.py
├── data
│   ├── dammam_case.csv          generated case instance (public data only)
│   └── districts_dmm.geojson    simplified district boundaries
├── results
│   ├── results.pkl.gz           all 345 runs
│   └── timing.json
├── figs                         figures and animation used above
└── maps
    └── dammam_routes.html       interactive map
```

## ▶️ How to run

**Colab (recommended):** click **Open in Colab**, then choose **Runtime → Run all**. No account, key, upload or manual download is needed.

**Locally:**
```bash
git clone https://github.com/salma-alsalem/ISE571-Green-Waste-Routing.git
cd ISE571-Green-Waste-Routing
pip install -r requirements.txt
jupyter notebook ISE571_Group12_GreenWasteRouting.ipynb
```

By default, the notebook loads the stored results of all 345 runs and rebuilds every table and figure in about a minute. To rerun everything:
- set `RERUN = True` in the notebook (about 4–5 h), or
- run `python exp.py main sweep ablation dmm event acsr0 v123 ql`.

## 📊 Data sources

| Data | Source | How it is loaded |
|---|---|---|
| 3000 waste sites, 3 depots, 3 facilities | [Lan et al. (2022), IEEE TEVC](https://github.com/Joe12138/Large-Scale-WCP-Dataset-For-M3CVRP) | raw GitHub URL in `wcvrp.py` |
| District boundaries (Dammam, Al-Khobar, Dhahran) | [Saudi Arabia regions, cities and districts](https://github.com/homaily/Saudi-Arabia-Regions-Cities-and-Districts) | `dammam.py` → `data/` |
| Population | GASTAT census 2022 | constants in `dammam.py` |
| Landfill location | Al Khaldi et al. (2021), J. Geogr. Inf. Syst. | constants in `dammam.py` |
| Aramco Stadium (match day) | public venue information | constants in `dammam.py` |

Depot locations, container counts and costs are stated assumptions; see the paper.

## 🛣️ Roadmap

- [x] Bi-objective model with load-dependent CO₂ and unloading threshold
- [x] NSGA-II and multi-objective ACS with adaptive versions
- [x] 345 seeded runs, parameter study, ablation and versions v1–v4 (incl. Q-learning)
- [x] Public-data Dammam case and AFC Asian Cup match-day scenario
- [x] Animated and interactive route maps
- [ ] Real road-network distances (OpenStreetMap)
- [ ] Depot and landfill choice inside the decoder
- [ ] Transfer-station scenario

---
<div align="center"><sub>ISE 571 Heuristic Search Methods · Industrial and Systems Engineering · KFUPM · 2026</sub></div>

# Decision Gates in Saudi Public Construction Projects: simulation code

Code and output files for the Monte Carlo simulation in the manuscript
"Decision Gates in Saudi Public Construction Projects: A Lifecycle Framework and Simulation Study" (Eltayeb Abuagla, 2026).
No field data were collected.

## Files
- `simulation_v7.py`: complete simulation (Part A: 15 scenarios; Part B: 61 scenarios; 10,000 replications each) and figures.
- `results_v7.txt`: output of the full run, source of all simulated numbers in Tables 4-8.
- `figure1_power.png`, `figure2_planning.png`: Figures 1 and 2.

## Requirements
Python 3 with numpy, scipy and matplotlib (results produced with Python 3.13.18, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2).

## Usage
- `python simulation_v7.py` reproduces everything (several hours) and writes both figures.
- `python simulation_v7.py START STOP` reruns only Part B scenarios with index START to STOP-1. Each scenario has its own seed.

Seeds: Part A `default_rng(20261208)`; Part B `default_rng([20261209, i])`.

# Distributed Spark Classification on Bank Marketing Dataset

This repository contains our Dockerized Apache Spark setup, dataset splitting/exploration scripts, and machine learning experiments on the Bank Marketing dataset (45,211 rows) using Decision Tree and Random Forest models to predict customer term deposit subscription (`y`).

## Repository Structure

- `compose.yaml` & `Dockerfile` — Docker cluster configuration and container image setup for the master and worker nodes.
- `bank-full.csv` — Full Bank Marketing dataset (45,211 rows).
- `bank_master.csv`, `bank_worker1.csv`, `bank_worker2.csv` — Partitioned dataset files placed across the master and worker nodes.
- `split_data.py` — Script used to split the dataset across nodes.
- `explore_data.py` & `simple_dataframe.py` — Initial data exploration and DataFrame checks.
- `part1_sequential.py` — Sequential training and evaluation of Decision Tree and Random Forest.
- `Part2-senario1.py` — Simultaneous execution using different dataset portions across algorithms.
- `part2-senario2DT.py` & `part2-senario2RF.py` — Simultaneous execution of separate Decision Tree and Random Forest jobs on the unified dataset.

## Experiments and Configurations

- **Part 1 (Sequential):** Trains Decision Tree and Random Forest one after another and records accuracy and training time.
- **Part 2 (Simultaneous):** Runs concurrent jobs across dataset portions (`Part2-senario1.py`) and on the unified dataset (`part2-senario2DT.py` and `part2-senario2RF.py`).
- **Resource Setups:** Tested worker configurations of `2 cores / 1500 MB` memory and `1 core / 1000 MB` memory.

## How to Run

1. Start the Spark cluster using `compose.yaml` (Docker Compose) and make sure the master and worker containers are running.
2. Verify that the dataset splits (`bank_master.csv`, `bank_worker1.csv`, `bank_worker2.csv`) and HTTP endpoints on the workers are accessible as expected by the scripts.
3. Run the scripts via `spark-submit` on the master node—for example:
  - Sequential run: `part1_sequential.py`
  - Simultaneous Scenario 1: `Part2-senario1.py`
  - Simultaneous Scenario 2: run `part2-senario2DT.py` and `part2-senario2RF.py` concurrently.
4. Check terminal outputs and the Spark Web UI to review execution times, resource usage, and model accuracy.

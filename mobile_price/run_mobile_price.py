"""Extra credit: k-NN, random forest and neural network on the Mobile Price
Classification dataset (Kaggle, 2000 phones, 14 numeric + 6 categorical attributes,
4 price classes).

Nothing here re-implements the algorithms or the experiment harness: it registers the
new dataset with common.py and calls the existing runners (knn/knn.py,
rf/run_random_forest.py, nn/run_neural_net.py), pointing their output at this folder
instead of the project's results/ and figures/.

First run prepare_data.py once, then (from the project folder):
    python mobile_price/run_mobile_price.py [knn] [rf] [nn]
No argument runs all three.
"""
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # knn.py calls plt.show(); save figures without opening windows
warnings.filterwarnings("ignore", message=".*non-interactive.*")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for sub in ("", "rf", "nn", "knn"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import common
import knn
import run_random_forest
import run_neural_net

NAME, TITLE = "mobile", "Mobile Price"
DATA_FILE = os.path.join(HERE, "data", "mobile_price.csv")
RESULTS, FIGURES = os.path.join(HERE, "results"), os.path.join(HERE, "figures")

# common.load_dataset joins DATA_DIR with this path; an absolute path wins, so the
# CSV can live in this folder. Labels are 0-3, so it is multiclass (macro F1).
common.DATASETS[NAME] = (DATA_FILE, "label", None)

# The runners write to <their ROOT>/results and <their ROOT>/figures.
knn.ROOT = Path(HERE)
run_random_forest.ROOT = HERE
run_neural_net.ROOT = HERE


def run_knn():
    knn.run_experiment(common.load_dataset(NAME), TITLE)


def run_rf():
    run_random_forest.run(NAME)


def run_nn():
    run_neural_net.run(NAME)


STEPS = {"knn": run_knn, "rf": run_rf, "nn": run_nn}

if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        sys.exit(f"{DATA_FILE} not found: run python mobile_price/prepare_data.py first")
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    for step in (sys.argv[1:] or list(STEPS)):
        print(f"=== {step} ===", flush=True)
        STEPS[step]()
        print(flush=True)

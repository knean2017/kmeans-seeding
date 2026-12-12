"""Make each CSV trial a searchable run in the local MLflow database."""

import csv
from pathlib import Path

import mlflow


def log_results(folder):
    database = Path(folder).resolve() / "tracking.db"
    mlflow.set_tracking_uri("sqlite:///" + database.as_posix())
    experiments = {
        "budgets": "Fixed budget",
        "yeast": "UCI Yeast",
        "spambase": "UCI Spambase",
    }
    # Parameters describe the experiment. Other CSV columns are measured results.
    parameter_names = ("scenario", "replicate", "pool", "passes", "budget", "k")

    for filename, experiment_name in experiments.items():
        mlflow.set_experiment(experiment_name)
        with (folder / f"{filename}.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                parameters = {key: row[key] for key in parameter_names if key in row}
                metrics = {key: float(value) for key, value in row.items() if key not in parameters}
                run_name = "-".join([filename, *parameters.values()])
                with mlflow.start_run(run_name=run_name):
                    mlflow.log_params(parameters)
                    mlflow.log_metrics(metrics)
                    mlflow.set_tag("source_table", filename + ".csv")


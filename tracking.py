"""Record every measured trial as a separate searchable MLflow run."""
from pathlib import Path
import csv
import time

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient


def log_results(folder):
    db = Path(folder).resolve() / "tracking.db"
    client = MlflowClient(tracking_uri="sqlite:///" + db.as_posix())
    for filename in ("budgets", "yeast", "spambase"):
        name = "Fixed budget" if filename == "budgets" else "UCI " + filename.capitalize()
        experiment = client.get_experiment_by_name(name)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(
            name, artifact_location="mlflow-artifacts:/kmeans")
        with (folder / f"{filename}.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                params = {key: row[key] for key in (
                    "scenario", "replicate", "pool", "passes", "budget", "k") if key in row}
                label = "-".join([filename] + list(params.values()))
                run = client.create_run(experiment_id, run_name=label)
                ts = int(time.time() * 1000)
                metrics = [Metric(key, float(value), ts, 0) for key, value in row.items()
                           if key not in params]
                client.log_batch(run.info.run_id, metrics=metrics,
                                 params=[Param(k, v) for k, v in params.items()],
                                 tags=[RunTag("source_table", filename + ".csv")])
                client.set_terminated(run.info.run_id)


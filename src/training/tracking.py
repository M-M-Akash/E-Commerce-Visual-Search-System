"""Keeps the history of the scores, and every training, in MLflow."""

import json
import logging
import os
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# Read by MLflow when it is imported. Don't send usage statistics, and give up quickly if the
# server isn't running.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

from mlflow import MlflowClient  # noqa: E402
from mlflow.entities import Metric, Param  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor  # noqa: E402

from src.encoders.exceptions import DeployError  # noqa: E402
from src.ml.config import ml_settings  # noqa: E402
from src.ml.encoder import LastLayer  # noqa: E402
from src.training.exceptions import MlflowUnavailable  # noqa: E402
from src.training.service import Summary  # noqa: E402

logging.getLogger("mlflow.system_metrics").setLevel(logging.WARNING)

EXPERIMENT = "encoder-quality"
# One run for good: its metrics get a point per measurement, which makes a line over time.
RUN = "store"

TRAINING_EXPERIMENT = "encoder-training"  # one run per training
RESOURCE_INTERVAL_SECONDS = 2
LAYER_FILE = "embedding_layer.safetensors"
PRODUCTS_FILE = "trained_on.json"


def _experiment_id(client: MlflowClient, name: str) -> str:
    experiment = client.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else client.create_experiment(name)


def _find_or_create_run(client: MlflowClient) -> str:
    experiment_id = _experiment_id(client, EXPERIMENT)
    runs = client.search_runs([experiment_id], f"attributes.run_name = '{RUN}'", max_results=1)
    run = runs[0] if runs else client.create_run(experiment_id, run_name=RUN)
    return run.info.run_id


def chart_values(summaries: Mapping[str, Summary]) -> dict[str, float]:
    """The few numbers worth a chart, by chart name. The command prints the rest."""
    store = summaries["all"]
    return {
        "ndcg_fixed_catalogue/all": store.ndcg_fixed_catalogue,
        "pairs/all": store.pairs,
        # Per category too: one getting worse can hide in the average.
        **{f"ndcg/{name}": summary.ndcg for name, summary in summaries.items()},
    }


def record(url: str, summaries: Mapping[str, Summary]) -> bool:
    """Add one point to every chart. False if MLflow can't be reached."""
    client = MlflowClient(tracking_uri=url)
    try:
        run_id = _find_or_create_run(client)
        step = len(client.get_metric_history(run_id, "ndcg/all")) + 1
        now = int(time.time() * 1000)
        client.log_batch(
            run_id,
            metrics=[
                Metric(name, value, now, step) for name, value in chart_values(summaries).items()
            ],
        )
    except MlflowException:
        return False
    return True


def check_running(url: str) -> None:
    try:
        MlflowClient(tracking_uri=url).search_experiments(max_results=1)
    except MlflowException as exc:
        raise MlflowUnavailable(
            f"MLflow at {url} did not answer, and the result is saved there. Start it with: "
            "docker compose --profile training up -d mlflow"
        ) from exc


class TrainingRun:
    """What a training saves in its MLflow run."""

    def __init__(self, client: MlflowClient, run_id: str, name: str) -> None:
        self._client, self._run_id, self.name = client, run_id, name

    def settings(self, values: Mapping[str, object]) -> None:
        params = [Param(name, str(value)) for name, value in values.items()]
        self._client.log_batch(self._run_id, params=params)

    def charts(self, charts: Mapping[str, Mapping[int, float]]) -> None:
        now = int(time.time() * 1000)
        metrics = [
            Metric(name, value, now, step)
            for name, points in charts.items()
            for step, value in points.items()
        ]
        for start in range(0, len(metrics), 1000):  # MLflow's limit per request
            self._client.log_batch(self._run_id, metrics=metrics[start : start + 1000])

    def model(self, layer: LastLayer, product_ids: Sequence[int]) -> None:
        """The trained layer, and what it was trained on."""
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, LAYER_FILE).write_bytes(layer.to_bytes())
            Path(folder, PRODUCTS_FILE).write_text(json.dumps({"product_ids": list(product_ids)}))
            self._client.log_artifacts(self._run_id, folder)

    def label(self, label: str) -> None:
        self._client.set_tag(self._run_id, "label", str(label))


@contextmanager
def training_run(url: str) -> Iterator[TrainingRun]:
    """A new run that also records the computer's CPU and memory. Marked failed on any error."""
    client = MlflowClient(tracking_uri=url)
    name = time.strftime("%Y-%m-%d %H:%M:%S")
    run = client.create_run(_experiment_id(client, TRAINING_EXPERIMENT), run_name=name)
    monitor = SystemMetricsMonitor(
        run.info.run_id, sampling_interval=RESOURCE_INTERVAL_SECONDS, tracking_uri=url
    )
    monitor.start()
    status = "FAILED"
    try:
        yield TrainingRun(client, run.info.run_id, name)
        status = "FINISHED"
    finally:
        monitor.finish()
        client.set_terminated(run.info.run_id, status)


@dataclass(frozen=True, slots=True)
class SavedTraining:
    run_id: str
    name: str
    label: str
    layer: LastLayer
    product_ids: list[int]
    scores: dict[str, float]  # nDCG of the whole store, by chart name
    lowest_right_score: float | None


def load_training(url: str, run: str | None) -> SavedTraining:
    """A finished training by its run's name or id, or the newest one."""
    check_running(url)
    client = MlflowClient(tracking_uri=url)
    found = client.search_runs(
        [_experiment_id(client, TRAINING_EXPERIMENT)],
        "attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    matching = [r for r in found if run in (None, r.info.run_id, r.info.run_name)]
    if not matching:
        raise DeployError(f"No finished training {run or ''} in MLflow at {url}.")
    chosen = matching[0]
    params, metrics = chosen.data.params, chosen.data.metrics
    trained_for = (params.get("encoder"), params.get("encoder_revision"))
    if trained_for != (ml_settings.ENCODER_CHECKPOINT, str(ml_settings.ENCODER_REVISION)):
        raise DeployError(f"This run was trained for another encoder: {trained_for}. Train again.")
    with tempfile.TemporaryDirectory() as folder:
        files = Path(client.download_artifacts(chosen.info.run_id, "", folder))
        layer = LastLayer.from_bytes((files / LAYER_FILE).read_bytes())
        product_ids = json.loads((files / PRODUCTS_FILE).read_text())["product_ids"]
    return SavedTraining(
        run_id=chosen.info.run_id,
        name=chosen.info.run_name,
        label=chosen.data.tags.get("label", "trial"),
        layer=layer,
        product_ids=product_ids,
        scores={k: metrics[k] for k in ("ndcg_current/all", "ndcg_new/all") if k in metrics},
        lowest_right_score=metrics.get("lowest_right_score"),
    )

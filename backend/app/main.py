import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware

from .action_model import (
    invalidate_action_model,
    load_action_model,
    predict_action,
    train_action_model,
)
from .action_schemas import ActionPredictionInput, ActionSampleInput
from .action_storage import ActionDatasetStore
from .constants import MIN_SAMPLES_PER_LABEL
from .model import evaluate_model, invalidate_model, load_model, predict, train_model
from .schemas import CustomLabelInput, PredictionInput, SampleInput, SampleUpdate
from .storage import CSV_COLUMNS, DatasetStore, DuplicateSampleError

app = FastAPI(title="Korean Finger Alphabet Recognition API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = DatasetStore()
test_store = DatasetStore(csv_filename="test_dataset.csv")
action_store = ActionDatasetStore()


def _data_dir() -> Path:
    return store.data_dir


def _test_report_path() -> Path:
    return _data_dir() / "independent_test_report.json"


def _invalidate_test_report() -> None:
    _test_report_path().unlink(missing_ok=True)


def _not_found_sample() -> HTTPException:
    return HTTPException(status_code=404, detail="Dataset sample not found")


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": load_model(_data_dir()) is not None,
        "action_model_ready": load_action_model(_data_dir()) is not None,
    }


@app.get("/api/labels")
def get_labels() -> dict[str, list[str]]:
    return {"labels": store.list_labels()}


@app.post("/api/labels", status_code=status.HTTP_201_CREATED)
def create_label(body: CustomLabelInput) -> dict[str, list[str]]:
    try:
        labels = store.add_custom_label(body.label)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"labels": labels}


@app.delete("/api/labels")
def delete_label(label: str = Query(..., min_length=1, max_length=24)) -> dict[str, Any]:
    try:
        labels, deleted_samples = store.delete_custom_label(label)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Custom label not found") from exc
    deleted_test_samples = test_store.delete_samples_for_label(label)
    invalidate_model(_data_dir())
    _invalidate_test_report()
    return {
        "labels": labels,
        "deleted_samples": deleted_samples,
        "deleted_test_samples": deleted_test_samples,
    }


@app.post("/api/samples", status_code=status.HTTP_201_CREATED)
def create_sample(body: SampleInput) -> dict[str, Any]:
    if body.label not in store.list_labels():
        raise HTTPException(status_code=422, detail="Unsupported label")
    try:
        sample = store.create_sample(body.label, body.landmarks, body.session_id)
    except DuplicateSampleError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "duplicate_sample",
                "message": "A near-identical sample with this label already exists.",
                "existing_sample_id": exc.sample_id,
            },
        ) from exc
    invalidate_model(_data_dir())
    _invalidate_test_report()
    return sample


@app.get("/api/samples")
def list_samples(label: Optional[str] = Query(default=None)) -> list[dict[str, str]]:
    if label is not None and label not in store.list_labels():
        raise HTTPException(status_code=422, detail="Unsupported label")
    samples = store.list_samples()
    if label is not None:
        samples = [sample for sample in samples if sample["label"] == label]
    return [{"id": sample["id"], "label": sample["label"]} for sample in samples]


@app.get("/api/samples/summary")
def dataset_summary() -> dict[str, Any]:
    samples = store.list_samples()
    counts = dict.fromkeys(store.list_labels(), 0)
    for sample in samples:
        counts[sample["label"]] += 1
    return {"total": len(samples), "by_label": counts}


@app.post("/api/test-samples", status_code=status.HTTP_201_CREATED)
def create_test_sample(body: SampleInput) -> dict[str, Any]:
    if body.label not in store.list_labels():
        raise HTTPException(status_code=422, detail="Unsupported label")
    try:
        sample = test_store.create_independent_sample(
            body.label,
            body.landmarks,
            comparison_samples=store.list_samples(),
            session_id=body.session_id,
        )
    except DuplicateSampleError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "duplicate_sample",
                "message": "A near-identical sample already exists in the training or test dataset.",
                "existing_sample_id": exc.sample_id,
            },
        ) from exc
    _invalidate_test_report()
    return sample


@app.get("/api/test-samples")
def list_test_samples(label: Optional[str] = Query(default=None)) -> list[dict[str, str]]:
    if label is not None and label not in store.list_labels():
        raise HTTPException(status_code=422, detail="Unsupported label")
    samples = test_store.list_samples()
    if label is not None:
        samples = [sample for sample in samples if sample["label"] == label]
    return [{"id": sample["id"], "label": sample["label"]} for sample in samples]


@app.get("/api/test-samples/summary")
def test_dataset_summary() -> dict[str, Any]:
    samples = test_store.list_samples()
    counts = dict.fromkeys(store.list_labels(), 0)
    for sample in samples:
        counts[sample["label"]] += 1
    return {"total": len(samples), "by_label": counts}


@app.get("/api/test-samples/export")
def export_test_samples() -> Response:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for sample in test_store.list_samples():
        writer.writerow(
            {
                **sample,
                "landmarks": json.dumps(sample["landmarks"], ensure_ascii=False),
            }
        )
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="test_dataset.csv"'},
    )


@app.delete("/api/test-samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_test_sample(sample_id: str) -> Response:
    if not test_store.delete_sample(sample_id):
        raise HTTPException(status_code=404, detail="Test sample not found")
    _invalidate_test_report()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/api/evaluate")
def evaluate_test_dataset() -> dict[str, Any]:
    try:
        artifact = load_model(_data_dir())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="Model has not been trained")

    samples = test_store.list_samples()
    if not samples:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "empty_test_dataset",
                "message": "Collect independent test samples before evaluation.",
            },
        )
    model_labels = {str(label) for label in artifact["estimator"].classes_}
    unknown_labels = sorted({sample["label"] for sample in samples} - model_labels)
    if unknown_labels:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "unknown_test_labels",
                "message": "Every test label must be present in the trained model.",
                "labels": unknown_labels,
            },
        )
    report = {
        **evaluate_model(artifact, samples),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    data_dir = _data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = _test_report_path()
    temporary_path = destination.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    temporary_path.replace(destination)
    return report


@app.get("/api/evaluate/report")
def get_test_evaluation_report() -> dict[str, Any]:
    path = _test_report_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="No independent test report is available")
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


@app.get("/api/evaluate/export")
def export_test_evaluation_report() -> Response:
    path = _test_report_path()
    if not path.exists():
        raise HTTPException(status_code=404, detail="No independent test report is available")
    return Response(
        content=path.read_text(encoding="utf-8"),
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="independent_test_report.json"'
        },
    )


@app.get("/api/samples/export")
def export_samples() -> Response:
    return export_dataset()


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> dict[str, Any]:
    sample = store.get_sample(sample_id)
    if sample is None:
        raise _not_found_sample()
    return sample


@app.put("/api/samples/{sample_id}")
def update_sample(sample_id: str, body: SampleUpdate) -> dict[str, Any]:
    if body.label is not None and body.label not in store.list_labels():
        raise HTTPException(status_code=422, detail="Unsupported label")
    try:
        updated = store.update_sample(
            sample_id,
            label=body.label,
            landmarks=body.landmarks,
        )
    except DuplicateSampleError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "duplicate_sample",
                "message": "A near-identical sample with this label already exists.",
                "existing_sample_id": exc.sample_id,
            },
        ) from exc
    if updated is None:
        raise _not_found_sample()
    invalidate_model(_data_dir())
    _invalidate_test_report()
    return updated


@app.delete("/api/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_sample(sample_id: str) -> Response:
    if not store.delete_sample(sample_id):
        raise _not_found_sample()
    invalidate_model(_data_dir())
    _invalidate_test_report()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/api/dataset/stats")
def dataset_stats() -> dict[str, Any]:
    samples = store.list_samples()
    counts = dict.fromkeys(store.list_labels(), 0)
    for sample in samples:
        counts[sample["label"]] += 1
    return {
        "total_samples": len(samples),
        "categories": counts,
        "minimum_samples_per_label_for_training": MIN_SAMPLES_PER_LABEL,
    }


@app.get("/api/dataset/export.csv")
def export_dataset() -> Response:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for sample in store.list_samples():
        writer.writerow(
            {
                **sample,
                "landmarks": json.dumps(sample["landmarks"], ensure_ascii=False),
            }
        )
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="dataset.csv"'},
    )


@app.post("/api/train")
def train() -> dict[str, Any]:
    try:
        report = train_model(store.list_samples(), _data_dir())
    except ValueError as exc:
        if exc.args and isinstance(exc.args[0], dict):
            raise HTTPException(status_code=409, detail=exc.args[0]) from exc
        raise
    _invalidate_test_report()
    return report


@app.get("/api/model/report")
def model_report() -> dict[str, Any]:
    try:
        artifact = load_model(_data_dir())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="Model has not been trained")
    return artifact["report"]


@app.post("/api/predict")
def predict_label(body: PredictionInput) -> dict[str, Any]:
    try:
        artifact = load_model(_data_dir())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="Model has not been trained")
    return predict(artifact, body.landmarks)


@app.get("/api/actions/summary")
def action_dataset_summary() -> dict[str, Any]:
    samples = action_store.list_samples()
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    return {"total": len(samples), "by_label": counts}


@app.get("/api/actions/samples")
def list_action_samples() -> list[dict[str, Any]]:
    return [
        {
            "id": sample["id"],
            "label": sample["label"],
            "frame_count": len(sample["frames"]),
        }
        for sample in action_store.list_samples()
    ]


@app.post("/api/actions/samples", status_code=status.HTTP_201_CREATED)
def create_action_sample(body: ActionSampleInput) -> dict[str, Any]:
    sample = action_store.create_sample(body.label, body.frames)
    invalidate_action_model(_data_dir())
    return {
        "id": sample["id"],
        "label": sample["label"],
        "frame_count": sample["frame_count"],
    }


@app.delete("/api/actions/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_action_sample(sample_id: str) -> Response:
    if not action_store.delete_sample(sample_id):
        raise HTTPException(status_code=404, detail="Action sample not found")
    invalidate_action_model(_data_dir())
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/api/actions/train")
def train_actions() -> dict[str, Any]:
    try:
        return train_action_model(action_store.list_samples(), _data_dir())
    except ValueError as exc:
        if exc.args and isinstance(exc.args[0], dict):
            raise HTTPException(status_code=409, detail=exc.args[0]) from exc
        raise


@app.get("/api/actions/report")
def action_model_report() -> dict[str, Any]:
    try:
        artifact = load_action_model(_data_dir())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="Action model has not been trained")
    return artifact["report"]


@app.post("/api/actions/predict")
def predict_action_label(body: ActionPredictionInput) -> dict[str, Any]:
    try:
        artifact = load_action_model(_data_dir())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if artifact is None:
        raise HTTPException(status_code=404, detail="Action model has not been trained")
    return predict_action(artifact, body.frames)

from math import cos, sin
from pathlib import Path
import shutil

import pytest
from fastapi.testclient import TestClient

from app import main
from app.action_storage import ActionDatasetStore
from app.constants import LABELS
from app.storage import DatasetStore


@pytest.fixture
def client(monkeypatch):
    data_dir = Path(__file__).resolve().parents[1] / ".test-data"
    shutil.rmtree(data_dir, ignore_errors=True)
    monkeypatch.setattr(main, "store", DatasetStore(data_dir))
    monkeypatch.setattr(
        main,
        "test_store",
        DatasetStore(data_dir, csv_filename="test_dataset.csv"),
    )
    monkeypatch.setattr(main, "action_store", ActionDatasetStore(data_dir))
    try:
        yield TestClient(main.app)
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


def landmarks(seed=0):
    return [
        {
            "x": sin(index * 0.21 + seed * 0.13),
            "y": cos(index * 0.31 + seed * 0.17),
            "z": sin(index * 0.11 + seed * 0.23),
        }
        for index in range(21)
    ]


def action_frames(seed=0):
    frames = []
    for frame_index in range(16):
        frame_seed = seed + frame_index * 0.07
        frames.append(
            {
                "left_hand": landmarks(frame_seed),
                "right_hand": landmarks(frame_seed + 0.4),
                "upper_body": landmarks(frame_seed + 0.8)[:8],
            }
        )
    return frames


def test_dataset_crud_and_export(client):
    created = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": landmarks()},
    )
    assert created.status_code == 201
    sample = created.json()

    listed = client.get("/api/samples", params={"label": "ㄱ"})
    assert listed.status_code == 200
    assert listed.json() == [{"id": sample["id"], "label": "ㄱ"}]
    assert client.get("/api/samples/summary").json()["total"] == 1
    assert client.get("/api/samples/summary").json()["by_label"]["ㄱ"] == 1

    updated = client.put(
        f"/api/samples/{sample['id']}",
        json={"label": "ㄴ"},
    )
    assert updated.status_code == 200
    assert updated.json()["label"] == "ㄴ"

    exported = client.get("/api/samples/export")
    assert exported.status_code == 200
    assert "landmarks" in exported.text
    assert "ㄴ" in exported.text

    deleted = client.delete(f"/api/samples/{sample['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/samples/{sample['id']}").status_code == 404


def test_rejects_non_21_landmarks(client):
    response = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": landmarks()[:20]},
    )
    assert response.status_code == 422


def test_accepts_xyz_triplets(client):
    points = [[index / 100, index / 200, index / 300] for index in range(21)]
    response = client.post(
        "/api/samples",
        json={
            "label": "ㄱ",
            "landmarks": points,
        },
    )
    assert response.status_code == 201
    assert response.json()["landmarks"][0] == {"x": 0.0, "y": 0.0, "z": 0.0}


def test_persists_optional_session_id(client):
    session_id = "capture-run-2026-11-12-a"
    response = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": landmarks(11), "session_id": session_id},
    )
    assert response.status_code == 201
    assert response.json()["session_id"] == session_id
    persisted_sample = DatasetStore(main.store.data_dir).list_samples()[0]
    assert persisted_sample["session_id"] == session_id

    legacy_sample = client.post(
        "/api/samples",
        json={"label": "ㄴ", "landmarks": landmarks(13)},
    )
    assert legacy_sample.status_code == 201
    assert legacy_sample.json()["session_id"] is None


def test_rejects_exact_and_near_duplicate_same_label(client):
    original = landmarks(1)
    created = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": original},
    )
    assert created.status_code == 201

    exact_duplicate = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": original},
    )
    assert exact_duplicate.status_code == 409
    assert exact_duplicate.json()["detail"]["code"] == "duplicate_sample"

    slightly_noisy = [point.copy() for point in original]
    slightly_noisy[0]["x"] += 0.001
    near_duplicate = client.post(
        "/api/samples",
        json={"label": "ㄱ", "landmarks": slightly_noisy},
    )
    assert near_duplicate.status_code == 409

    other_label_same_landmarks = client.post(
        "/api/samples",
        json={"label": "ㄴ", "landmarks": original},
    )
    assert other_label_same_landmarks.status_code == 201


def test_ignores_optional_browser_landmark_metadata(client):
    points = [
        {"x": index / 100, "y": index / 200, "z": index / 300, "visibility": 0.9}
        for index in range(21)
    ]
    response = client.post("/api/samples", json={"label": "ㄱ", "landmarks": points})
    assert response.status_code == 201
    assert set(response.json()["landmarks"][0]) == {"x", "y", "z"}


def test_training_requires_all_labels_and_prediction_requires_model(client):
    assert client.get("/api/health").json() == {
        "status": "ok",
        "model_ready": False,
        "action_model_ready": False,
    }
    for seed in (0, 5):
        response = client.post(
            "/api/samples",
            json={"label": "ㄱ", "landmarks": landmarks(seed)},
        )
        assert response.status_code == 201
    train_response = client.post("/api/train")
    assert train_response.status_code == 409
    assert train_response.json()["detail"]["code"] == "insufficient_categories"
    assert train_response.json()["detail"]["categories"] == {"ㄱ": 2}
    assert train_response.json()["detail"]["required_per_label"] == 3

    prediction = client.post("/api/predict", json={"landmarks": landmarks()})
    assert prediction.status_code == 404
    assert client.get("/api/model/report").status_code == 404


def test_custom_labels_can_be_saved_and_trained(client):
    created_label = client.post("/api/labels", json={"label": "你好"})
    assert created_label.status_code == 201
    assert "你好" in created_label.json()["labels"]
    assert "你好" in DatasetStore(main.store.data_dir).list_labels()
    assert client.post("/api/labels", json={"label": "你好"}).status_code == 409
    assert client.post(
        "/api/samples",
        json={"label": "未登记", "landmarks": landmarks(50)},
    ).status_code == 422

    for label, offset in (("ㄱ", 0), ("你好", 10)):
        for variation in range(3):
            response = client.post(
                "/api/samples",
                json={
                    "label": label,
                    "landmarks": landmarks(offset + variation),
                },
            )
            assert response.status_code == 201

    assert client.get("/api/samples/summary").json()["by_label"]["你好"] == 3
    report_response = client.post("/api/train")
    assert report_response.status_code == 200
    assert report_response.json()["labels"] == ["ㄱ", "你好"]
    assert client.get("/api/health").json()["model_ready"] is True
    assert (main.store.data_dir / "random_forest.joblib").exists()

    test_sample = client.post(
        "/api/test-samples",
        json={"label": "你好", "landmarks": landmarks(90)},
    )
    assert test_sample.status_code == 201
    deleted_label = client.delete("/api/labels", params={"label": "你好"})
    assert deleted_label.status_code == 200
    assert deleted_label.json()["deleted_samples"] == 3
    assert deleted_label.json()["deleted_test_samples"] == 1
    assert "你好" not in deleted_label.json()["labels"]
    assert client.get("/api/samples/summary").json()["total"] == 3
    assert client.get("/api/test-samples/summary").json()["total"] == 0
    assert client.get("/api/samples", params={"label": "你好"}).status_code == 422
    assert client.get("/api/health").json()["model_ready"] is False
    assert not (main.store.data_dir / "random_forest.joblib").exists()

    assert client.delete("/api/labels", params={"label": "ㄱ"}).status_code == 409
    assert client.delete("/api/labels", params={"label": "不存在"}).status_code == 404


def test_training_report_and_prediction(client):
    for label_index, label in enumerate(LABELS):
        for variation in range(3):
            response = client.post(
                "/api/samples",
                json={
                    "label": label,
                    "landmarks": landmarks(label_index * 3 + variation),
                },
            )
            assert response.status_code == 201

    report_response = client.post("/api/train")
    assert report_response.status_code == 200
    report = report_response.json()
    assert {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "labels",
        "per_class",
        "confusion_matrix",
        "train_size",
        "test_size",
    }.issubset(report)
    assert report["train_size"] + report["test_size"] == 3 * len(LABELS)
    assert "수집 세션은 추적하지 않으므로" in report["metric_caveat"]
    assert all(
        0.0 <= report[metric] <= 1.0
        for metric in ("accuracy", "precision", "recall", "f1_score")
    )
    assert len(report["per_class"]) == len(LABELS)
    assert len(report["confusion_matrix"]) == len(LABELS)
    assert client.get("/api/health").json()["model_ready"] is True

    prediction = client.post("/api/predict", json={"landmarks": landmarks(0)})
    assert prediction.status_code == 200
    assert set(prediction.json()) == {"label", "confidence"}
    assert prediction.json()["label"] in LABELS
    assert 0.0 <= prediction.json()["confidence"] <= 1.0
    assert client.get("/api/model/report").json() == report

    added_sample = client.post(
        "/api/samples",
        json={"label": LABELS[0], "landmarks": landmarks(100)},
    )
    assert added_sample.status_code == 201
    assert client.get("/api/model/report").status_code == 404
    assert client.post("/api/predict", json={"landmarks": landmarks(0)}).status_code == 404


def test_independent_test_dataset_evaluation(client):
    for label_index, label in enumerate(LABELS[:2]):
        for variation in range(3):
            trained = client.post(
                "/api/samples",
                json={
                    "label": label,
                    "landmarks": landmarks(label_index * 10 + variation),
                },
            )
            assert trained.status_code == 201
    assert client.post("/api/train").status_code == 200

    duplicate = client.post(
        "/api/test-samples",
        json={"label": LABELS[0], "landmarks": landmarks(0)},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "duplicate_sample"

    for label_index, label in enumerate(LABELS[:2]):
        response = client.post(
            "/api/test-samples",
            json={
                "label": label,
                "landmarks": landmarks(100 + label_index * 10),
            },
        )
        assert response.status_code == 201

    summary = client.get("/api/test-samples/summary").json()
    assert summary["total"] == 2
    assert summary["by_label"][LABELS[0]] == 1
    assert len(client.get("/api/test-samples").json()) == 2
    assert (main.store.data_dir / "test_dataset.csv").exists()
    test_export = client.get("/api/test-samples/export")
    assert test_export.status_code == 200
    assert "landmarks" in test_export.text

    report_response = client.post("/api/evaluate")
    assert report_response.status_code == 200
    report = report_response.json()
    assert report["test_size"] == 2
    diagonal = sum(report["confusion_matrix"][index][index] for index in range(2))
    assert report["error_count"] == 2 - diagonal
    assert report["error_rate"] == pytest.approx(1 - report["accuracy"])
    assert sum(sum(row) for row in report["confusion_matrix"]) == 2
    assert report["labels"] == LABELS[:2]
    assert (main.store.data_dir / "independent_test_report.json").exists()
    assert client.get("/api/evaluate/report").json() == report
    report_export = client.get("/api/evaluate/export")
    assert report_export.status_code == 200
    assert "attachment;" in report_export.headers["content-disposition"]
    assert report_export.json() == report

    test_sample_id = client.get("/api/test-samples").json()[0]["id"]
    assert client.delete(f"/api/test-samples/{test_sample_id}").status_code == 204
    assert client.get("/api/test-samples/summary").json()["total"] == 1
    assert client.get("/api/evaluate/report").status_code == 404


def test_training_changes_invalidate_saved_independent_report(client):
    for label_index, label in enumerate(LABELS[:2]):
        for variation in range(3):
            client.post(
                "/api/samples",
                json={
                    "label": label,
                    "landmarks": landmarks(label_index * 10 + variation),
                },
            )
    assert client.post("/api/train").status_code == 200
    for label_index, label in enumerate(LABELS[:2]):
        assert client.post(
            "/api/test-samples",
            json={
                "label": label,
                "landmarks": landmarks(100 + label_index * 10),
            },
        ).status_code == 201
    assert client.post("/api/evaluate").status_code == 200
    assert client.get("/api/evaluate/export").status_code == 200

    assert client.post("/api/train").status_code == 200
    assert client.get("/api/evaluate/report").status_code == 404
    assert client.get("/api/evaluate/export").status_code == 404


def test_independent_evaluation_requires_a_trained_model_and_known_labels(client):
    assert client.post("/api/evaluate").status_code == 404

    for label_index, label in enumerate(LABELS[:2]):
        for variation in range(3):
            client.post(
                "/api/samples",
                json={
                    "label": label,
                    "landmarks": landmarks(label_index * 10 + variation),
                },
            )
    assert client.post("/api/train").status_code == 200
    empty_report = client.post("/api/evaluate")
    assert empty_report.status_code == 409
    assert empty_report.json()["detail"]["code"] == "empty_test_dataset"

    assert client.post("/api/labels", json={"label": "새 라벨"}).status_code == 201
    test_sample = client.post(
        "/api/test-samples",
        json={"label": "새 라벨", "landmarks": landmarks(200)},
    )
    assert test_sample.status_code == 201
    unknown_label_report = client.post("/api/evaluate")
    assert unknown_label_report.status_code == 409
    assert unknown_label_report.json()["detail"]["code"] == "unknown_test_labels"


def test_action_capture_training_prediction_and_invalidation(client):
    assert client.get("/api/actions/summary").json() == {"total": 0, "by_label": {}}
    assert client.post(
        "/api/actions/samples",
        json={"label": "안녕하세요", "frames": action_frames()[:11]},
    ).status_code == 422
    assert client.post(
        "/api/actions/samples",
        json={
            "label": "안녕하세요",
            "frames": [
                {
                    "left_hand": landmarks(),
                    "right_hand": landmarks(1),
                    "upper_body": landmarks(2)[:8],
                }
            ] * 12,
        },
    ).status_code == 201
    assert client.post("/api/actions/train").status_code == 409

    sample_ids = []
    for label, offset in (("안녕하세요", 0), ("이름", 50)):
        for variation in range(3):
            response = client.post(
                "/api/actions/samples",
                json={
                    "label": label,
                    "frames": action_frames(offset + variation * 3),
                },
            )
            assert response.status_code == 201
            sample_ids.append(response.json()["id"])

    assert client.get("/api/actions/summary").json() == {
        "total": 7,
        "by_label": {"안녕하세요": 4, "이름": 3},
    }
    assert len(client.get("/api/actions/samples").json()) == 7

    training = client.post("/api/actions/train")
    assert training.status_code == 200
    report = training.json()
    assert report["labels"] == ["안녕하세요", "이름"]
    assert report["train_size"] + report["test_size"] == 7
    assert client.get("/api/health").json()["action_model_ready"] is True
    assert client.get("/api/actions/report").status_code == 200

    prediction = client.post(
        "/api/actions/predict",
        json={"frames": action_frames(1)},
    )
    assert prediction.status_code == 200
    assert prediction.json()["label"] in {"안녕하세요", "이름"}
    assert 0.0 <= prediction.json()["confidence"] <= 1.0

    assert client.delete(
        f"/api/actions/samples/{sample_ids[0]}"
    ).status_code == 204
    assert client.get("/api/health").json()["action_model_ready"] is False
    assert client.get("/api/actions/report").status_code == 404


def test_action_capture_rejects_bad_frame_shape_and_label(client):
    malformed_frames = action_frames()
    malformed_frames[0]["left_hand"] = landmarks()[:20]
    assert client.post(
        "/api/actions/samples",
        json={"label": "안녕하세요", "frames": malformed_frames},
    ).status_code == 422
    malformed_frames = action_frames()
    malformed_frames[0]["upper_body"] = landmarks()[:7]
    assert client.post(
        "/api/actions/samples",
        json={"label": "안녕하세요", "frames": malformed_frames},
    ).status_code == 422
    assert client.post(
        "/api/actions/samples",
        json={"label": "   ", "frames": action_frames()},
    ).status_code == 422
    untracked_frames = action_frames()
    for frame in untracked_frames:
        frame["left_hand"] = None
        frame["right_hand"] = None
    assert client.post(
        "/api/actions/samples",
        json={"label": "안녕하세요", "frames": untracked_frames},
    ).status_code == 422


def test_new_action_dataset_is_separate_from_legacy_single_hand_data(client):
    legacy_path = main.store.data_dir / "action_samples.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text('[{"frames":[[]]}]', encoding="utf-8")
    assert client.get("/api/actions/summary").json() == {"total": 0, "by_label": {}}
    assert client.post(
        "/api/actions/samples",
        json={"label": "안녕하세요", "frames": action_frames()},
    ).status_code == 201
    assert legacy_path.read_text(encoding="utf-8") == '[{"frames":[[]]}]'

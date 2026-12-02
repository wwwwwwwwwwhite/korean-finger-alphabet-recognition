import os
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .action_schemas import (
    MAX_ACTION_FRAMES,
    MIN_ACTION_FRAMES,
    UPPER_BODY_LANDMARK_COUNT,
    ActionFrame,
)

ACTION_FRAME_COUNT = 24
MIN_ACTION_SAMPLES_PER_LABEL = 3
UPPER_BODY_POSE_SCALE_FALLBACK = 0.1


def action_model_path(data_dir: Path) -> Path:
    return data_dir / "action_random_forest_body.joblib"


def invalidate_action_model(data_dir: Path) -> None:
    action_model_path(data_dir).unlink(missing_ok=True)


def sequence_features(frames: list[ActionFrame]) -> np.ndarray:
    if not MIN_ACTION_FRAMES <= len(frames) <= MAX_ACTION_FRAMES:
        raise ValueError(
            f"an action must contain {MIN_ACTION_FRAMES} to {MAX_ACTION_FRAMES} frames"
        )
    if any(not isinstance(frame, ActionFrame) for frame in frames):
        frames = [ActionFrame.model_validate(frame) for frame in frames]

    positions = np.linspace(0, len(frames) - 1, ACTION_FRAME_COUNT)
    lower = np.floor(positions).astype(int)
    upper = np.ceil(positions).astype(int)
    weight = positions - lower

    def interpolate_landmarks(
        getter: Any, landmark_count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros((len(frames), landmark_count, 3), dtype=np.float64)
        present = np.zeros((len(frames), landmark_count), dtype=np.float64)
        for frame_index, frame in enumerate(frames):
            points = getter(frame)
            if points is None:
                continue
            for point_index, point in enumerate(points):
                if point is None:
                    continue
                values[frame_index, point_index] = (point.x, point.y, point.z)
                present[frame_index, point_index] = 1.0
        sampled_values = (
            values[lower] * (1 - weight[:, None, None])
            + values[upper] * weight[:, None, None]
        )
        sampled_presence = np.minimum(present[lower], present[upper])
        exact_samples = lower == upper
        sampled_presence[exact_samples] = present[lower[exact_samples]]
        return sampled_values, sampled_presence

    upper_body, body_presence = interpolate_landmarks(
        lambda frame: frame.upper_body, UPPER_BODY_LANDMARK_COUNT
    )
    left_hand, left_presence = interpolate_landmarks(lambda frame: frame.left_hand, 21)
    right_hand, right_presence = interpolate_landmarks(lambda frame: frame.right_hand, 21)

    # Pose indices are shoulders, elbows, wrists, and hips, in that order.
    shoulder_center = (upper_body[:, 0] + upper_body[:, 1]) / 2
    hip_center = (upper_body[:, 6] + upper_body[:, 7]) / 2
    shoulder_available = (body_presence[:, 0] * body_presence[:, 1]) > 0
    hip_available = (body_presence[:, 6] * body_presence[:, 7]) > 0
    torso_center = np.where(
        shoulder_available[:, None],
        shoulder_center,
        np.where(hip_available[:, None], hip_center, 0),
    )
    shoulder_width = np.linalg.norm(upper_body[:, 0] - upper_body[:, 1], axis=1)
    hip_width = np.linalg.norm(upper_body[:, 6] - upper_body[:, 7], axis=1)
    scale = np.where(
        (shoulder_available & (shoulder_width > 1e-3)),
        shoulder_width,
        np.where(hip_available & (hip_width > 1e-3), hip_width, UPPER_BODY_POSE_SCALE_FALLBACK),
    )
    scale = np.maximum(scale, 1e-3)

    def normalize_relative(values: np.ndarray) -> np.ndarray:
        normalized = (values - torso_center[:, None, :]) / scale[:, None, None]
        return normalized

    normalized_body = normalize_relative(upper_body) * body_presence[:, :, None]
    normalized_left = normalize_relative(left_hand) * left_presence[:, :, None]
    normalized_right = normalize_relative(right_hand) * right_presence[:, :, None]
    presence_flags = np.concatenate(
        (
            body_presence,
            left_presence,
            right_presence,
        ),
        axis=1,
    )
    feature_frames = np.concatenate(
        (
            normalized_body.reshape(ACTION_FRAME_COUNT, -1),
            normalized_left.reshape(ACTION_FRAME_COUNT, -1),
            normalized_right.reshape(ACTION_FRAME_COUNT, -1),
            presence_flags,
        ),
        axis=1,
    )
    return feature_frames.reshape(-1)


def train_action_model(
    samples: list[dict[str, Any]], data_dir: Path
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["label"]] = counts.get(sample["label"], 0) + 1
    insufficient = {
        label: count
        for label, count in sorted(counts.items())
        if count < MIN_ACTION_SAMPLES_PER_LABEL
    }
    if insufficient or len(counts) < 2:
        raise ValueError(
            {
                "code": "insufficient_action_categories",
                "message": (
                    "Training requires at least two action labels with at least "
                    f"{MIN_ACTION_SAMPLES_PER_LABEL} clips each."
                ),
                "required_per_label": MIN_ACTION_SAMPLES_PER_LABEL,
                "categories": insufficient,
                "minimum_categories": 2,
            }
        )

    labels = sorted(counts)
    features = np.vstack(
        [
            sequence_features(
                [ActionFrame.model_validate(frame) for frame in sample["frames"]]
            )
            for sample in samples
        ]
    )
    targets = np.asarray([sample["label"] for sample in samples])
    test_size = max(len(labels), int(np.ceil(len(samples) * 0.2)))
    train_features, test_features, train_targets, test_targets = train_test_split(
        features,
        targets,
        test_size=test_size,
        random_state=42,
        stratify=targets,
    )
    estimator = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    estimator.fit(train_features, train_targets)
    predictions = estimator.predict(test_features)
    report_data = classification_report(
        test_targets,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report = {
        "labels": labels,
        "accuracy": float(accuracy_score(test_targets, predictions)),
        "per_class": [
            {
                "label": label,
                "precision": float(report_data[label]["precision"]),
                "recall": float(report_data[label]["recall"]),
                "f1_score": float(report_data[label]["f1-score"]),
                "support": int(report_data[label]["support"]),
            }
            for label in labels
        ],
        "train_size": len(train_targets),
        "test_size": len(test_targets),
        "metric_caveat": (
            "클립 단위로 층화 분할해 평가했습니다. 같은 세션에서 녹화한 클립은 서로 "
            "연관될 수 있으므로 테스트 점수가 실제보다 높게 나타날 수 있습니다."
        ),
    }

    estimator.fit(features, targets)
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = action_model_path(data_dir)
    temporary_path = destination.with_suffix(".joblib.tmp")
    joblib.dump({"estimator": estimator, "report": report}, temporary_path)
    os.replace(temporary_path, destination)
    return report


def load_action_model(data_dir: Path) -> Optional[dict[str, Any]]:
    path = action_model_path(data_dir)
    if not path.exists():
        return None
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "estimator" not in artifact or "report" not in artifact:
        raise ValueError("saved action model artifact is invalid")
    return artifact


def predict_action(
    artifact: dict[str, Any], frames: list[ActionFrame]
) -> dict[str, Any]:
    features = sequence_features(frames).reshape(1, -1)
    estimator = artifact["estimator"]
    probabilities = estimator.predict_proba(features)[0]
    best_index = int(np.argmax(probabilities))
    return {
        "label": str(estimator.classes_[best_index]),
        "confidence": float(probabilities[best_index]),
    }

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from .action_schemas import (
    MAX_ACTION_FRAMES,
    MIN_ACTION_FRAMES,
    ActionFrame,
    action_sample_dict,
)
from .schemas import normalize_label
from .storage import default_data_dir


class ActionDatasetStore:
    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or default_data_dir()
        self.samples_path = self.data_dir / "action_samples_body.json"
        self._lock = threading.RLock()

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.samples_path.exists():
            return []
        with self.samples_path.open("r", encoding="utf-8") as source:
            stored = json.load(source)
        if not isinstance(stored, list):
            raise ValueError("action dataset must be a list")
        for sample in stored:
            if (
                not isinstance(sample, dict)
                or not isinstance(sample.get("id"), str)
                or not isinstance(sample.get("label"), str)
                or not isinstance(sample.get("frames"), list)
            ):
                raise ValueError("action dataset contains an invalid sample")
            sample["label"] = normalize_label(sample["label"])
            if not MIN_ACTION_FRAMES <= len(sample["frames"]) <= MAX_ACTION_FRAMES:
                raise ValueError("action dataset contains an invalid frame count")
            sample["frames"] = [
                ActionFrame.model_validate(frame).model_dump()
                for frame in sample["frames"]
            ]
        return stored

    def _write_unlocked(self, samples: list[dict[str, Any]]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = self.samples_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8") as destination:
            json.dump(samples, destination, ensure_ascii=False, separators=(",", ":"))
        os.replace(temporary_path, self.samples_path)

    def list_samples(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked()

    def create_sample(self, label: str, frames: list[ActionFrame]) -> dict[str, Any]:
        with self._lock:
            samples = self._read_unlocked()
            sample = action_sample_dict(str(uuid.uuid4()), label, frames)
            samples.append(sample)
            self._write_unlocked(samples)
            return sample

    def delete_sample(self, sample_id: str) -> bool:
        with self._lock:
            samples = self._read_unlocked()
            remaining = [sample for sample in samples if sample["id"] != sample_id]
            if len(remaining) == len(samples):
                return False
            self._write_unlocked(remaining)
            return True

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .schemas import Landmark, normalize_label

MIN_ACTION_FRAMES = 12
MAX_ACTION_FRAMES = 120
UPPER_BODY_LANDMARK_COUNT = 8


class ActionFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left_hand: Optional[list[Landmark]] = None
    right_hand: Optional[list[Landmark]] = None
    upper_body: list[Optional[Landmark]]

    @model_validator(mode="after")
    def validate_frame_landmarks(self) -> "ActionFrame":
        for hand in (self.left_hand, self.right_hand):
            if hand is not None and len(hand) != 21:
                raise ValueError("each detected hand must contain exactly 21 landmarks")
        if len(self.upper_body) != UPPER_BODY_LANDMARK_COUNT:
            raise ValueError(
                f"upper_body must contain exactly {UPPER_BODY_LANDMARK_COUNT} landmarks"
            )
        return self


class ActionSequenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: list[ActionFrame]

    @field_validator("frames")
    @classmethod
    def validate_frames(cls, value: list[ActionFrame]) -> list[ActionFrame]:
        if not MIN_ACTION_FRAMES <= len(value) <= MAX_ACTION_FRAMES:
            raise ValueError(
                f"an action must contain {MIN_ACTION_FRAMES} to "
                f"{MAX_ACTION_FRAMES} frames"
            )
        tracked_hand_frames = sum(
            frame.left_hand is not None or frame.right_hand is not None
            for frame in value
        )
        if tracked_hand_frames < MIN_ACTION_FRAMES:
            raise ValueError(
                f"an action must contain at least {MIN_ACTION_FRAMES} "
                "frames with a detected hand"
            )
        return value


class ActionSampleInput(ActionSequenceInput):
    label: str

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        return normalize_label(value)


class ActionPredictionInput(ActionSequenceInput):
    pass


def action_sample_dict(
    sample_id: str, label: str, frames: list[ActionFrame]
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "label": label,
        "frame_count": len(frames),
        "frames": [frame.model_dump() for frame in frames],
    }

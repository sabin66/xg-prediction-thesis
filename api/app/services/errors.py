"""Shared error and warning types for shot analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping


class IssueCode(StrEnum):
    """Stable machine-readable codes returned by the analysis pipeline."""

    CALIBRATION_FAILED = "CALIBRATION_FAILED"
    BALL_NOT_DETECTED = "BALL_NOT_DETECTED"
    MULTIPLE_BALLS_DETECTED = "MULTIPLE_BALLS_DETECTED"
    MULTIPLE_BALL_CANDIDATES = "MULTIPLE_BALL_CANDIDATES"
    LOW_BALL_CONFIDENCE = "LOW_BALL_CONFIDENCE"
    POSITION_OUTSIDE_PITCH = "POSITION_OUTSIDE_PITCH"
    INVALID_METADATA = "INVALID_METADATA"
    PREDICTION_FAILED = "PREDICTION_FAILED"
    INVALID_BALL_SELECTION = "INVALID_BALL_SELECTION"


@dataclass(frozen=True)
class AnalysisIssue:
    """A serializable warning or error description."""

    code: IssueCode
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
        }
        if self.details:
            result["details"] = dict(self.details)
        return result


class AnalysisError(RuntimeError):
    """Expected pipeline failure carrying a stable public error code."""

    def __init__(
        self,
        code: IssueCode,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.issue = AnalysisIssue(code, message, details or {})

    @property
    def code(self) -> IssueCode:
        return self.issue.code

    def to_result(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error": self.issue.to_dict(),
            "warnings": [],
        }


def warning(
    code: IssueCode,
    message: str,
    **details: Any,
) -> AnalysisIssue:
    """Create a warning using the same schema as public errors."""

    return AnalysisIssue(code, message, details)

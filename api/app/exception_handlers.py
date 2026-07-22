from __future__ import annotations

from fastapi import Request, status
from fastapi.responses import JSONResponse

from .services.errors import AnalysisError, IssueCode


ERROR_STATUS_CODES: dict[IssueCode, int] = {
    IssueCode.INVALID_METADATA: status.HTTP_422_UNPROCESSABLE_CONTENT,
    IssueCode.BALL_NOT_DETECTED: status.HTTP_422_UNPROCESSABLE_CONTENT,
    IssueCode.CALIBRATION_FAILED: status.HTTP_422_UNPROCESSABLE_CONTENT,
    IssueCode.PREDICTION_FAILED: status.HTTP_500_INTERNAL_SERVER_ERROR,
    IssueCode.INVALID_BALL_SELECTION: status.HTTP_422_UNPROCESSABLE_CONTENT,
}


async def analysis_error_handler(
    _request: Request,
    exc: AnalysisError,
) -> JSONResponse:
    """Convert a domain-level AnalysisError into a JSON HTTP response."""

    status_code = ERROR_STATUS_CODES.get(
        exc.code,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
    return JSONResponse(
        status_code=status_code,
        content=exc.to_result(),
    )

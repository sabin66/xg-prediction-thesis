from pydantic import BaseModel
from typing import Any, Literal

class BallDetectionResponse(BaseModel):
    source: Literal["automatic","manual"]
    confidence: float | None
    bbox: list[float]
    pixel_x: float
    pixel_y: float
    position_point: str
    center: list[float]
    bottom_center: list[float]
    detections_count: int

class PositionResponse(BaseModel):
    world_x: float
    world_y: float
    statsbomb_x: float
    statsbomb_y: float

class GeometryResponse(BaseModel):
    distance_to_goal: float
    angle_to_goal: float

class PredictionResponse(BaseModel):
    xg: float
    model: str

class AnalysisWarningResponse(BaseModel):
    code: str
    message: str
    details: dict[str,Any] | None

class AnalyzeResponse(BaseModel):
    status: str
    ball_detection: BallDetectionResponse
    position: PositionResponse
    geometry: GeometryResponse
    prediction: PredictionResponse
    warnings: list[AnalysisWarningResponse]

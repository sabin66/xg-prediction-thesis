from pydantic import BaseModel
from typing import Any

class HealthResponse(BaseModel):
    status: str

class ModelInfoResponse(BaseModel):
    status: str
    model: str
    filename: str
    classes: list[int]
    columns: list[str]
    positive_class: int

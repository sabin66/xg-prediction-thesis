from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
import numpy as np
import cv2
from starlette.concurrency import run_in_threadpool
from api.app.schemas.analysis import AnalyzeResponse
from api.app.services.errors import AnalysisError, IssueCode

MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
router = APIRouter()

@router.post("/analyze",response_model=AnalyzeResponse)
async def analyze(request: Request,
    image: UploadFile = File(...),
    goal_side: str = Form(...),
    minute: int = Form(...),
    second: int = Form(...),
    shot_body_part: str = Form(...),
    shot_type: str = Form(...),
    shot_technique: str = Form(...),
    play_pattern: str = Form(...),
    under_pressure: bool = Form(...),
    ball_x1: float | None = Form(None),
    ball_y1: float | None = Form(None),
    ball_x2: float | None = Form(None),
    ball_y2: float | None = Form(None),
):
    if image.content_type not in {'image/png','image/jpeg'}:
        raise HTTPException(415,"Nieobsługiwany typ pliku.")
    img = await image.read()
    if len(img) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(413,"Plik jest za duży. Maksymalny rozmiar to 10MB.")
    if not img:
        raise HTTPException(400)
    img_np = np.frombuffer(img,dtype=np.uint8)
    img_cv2 = cv2.imdecode(img_np,cv2.IMREAD_COLOR)
    if img_cv2 is None:
        raise HTTPException(400)

    analyzer = request.app.state.shot_analyzer
    lock = request.app.state.analysis_lock

    metadata = {
    "goal_side": goal_side,
    "minute": minute,
    "second": second,
    "shot_body_part": shot_body_part,
    "shot_type": shot_type,
    "shot_technique": shot_technique,
    "play_pattern": play_pattern,
    "under_pressure": under_pressure,
    }

    manual_coordinates = (ball_x1, ball_y1, ball_x2, ball_y2)
    supplied_coordinates = sum(
        coordinate is not None for coordinate in manual_coordinates
    )
    if supplied_coordinates not in (0, 4):
        raise AnalysisError(
            IssueCode.INVALID_BALL_SELECTION,
            "Provide either all four manual ball coordinates or none of them.",
            details={
                "required_fields": ["ball_x1", "ball_y1", "ball_x2", "ball_y2"]
            },
        )

    manual_ball_bbox = None
    if supplied_coordinates == 4:
        manual_ball_bbox = (
            float(ball_x1),
            float(ball_y1),
            float(ball_x2),
            float(ball_y2),
        )

    async with lock:
        return await run_in_threadpool(
            analyzer.analyze,
            img_cv2,
            metadata,
            manual_ball_bbox=manual_ball_bbox,
        )
    

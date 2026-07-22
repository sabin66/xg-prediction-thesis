from fastapi import APIRouter, Request
from api.app.schemas.system import HealthResponse, ModelInfoResponse

router = APIRouter()

@router.get("/health",response_model=HealthResponse)
async def health_check():
    return {"status":"ok"}

@router.get("/model-info",response_model=ModelInfoResponse)
async def get_model_info(request: Request):
    analyzer = request.app.state.shot_analyzer
    predictor = analyzer.xg_predictor
    classes = predictor.pipeline.classes_.tolist()
    positive_class = classes[predictor.positive_class_index]
    return {
        "status":"ready",
        "model":predictor.model_name,
        "filename":predictor.model_path.name,
        "classes":classes,
        "columns":predictor.pipeline.feature_names_in_.tolist(),
        "positive_class":positive_class
    }
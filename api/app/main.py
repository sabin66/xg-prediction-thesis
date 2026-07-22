from fastapi import FastAPI
from contextlib import asynccontextmanager
from api.app.routers import system, analyze
from api.app.services.shot_analyzer import build_default_analyzer
from api.app.services.errors import AnalysisError
from api.app.exception_handlers import analysis_error_handler
import asyncio

@asynccontextmanager
async def lifespan(app):
    app.state.shot_analyzer = build_default_analyzer(device='cpu')
    app.state.analysis_lock = asyncio.Lock()
    yield
    del app.state.shot_analyzer
    del app.state.analysis_lock

app = FastAPI(lifespan=lifespan)
app.add_exception_handler(AnalysisError,analysis_error_handler)
app.include_router(system.router)
app.include_router(analyze.router)

@app.get("/")
async def root():
    return {"message":"Hello World"}




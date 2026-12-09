"""FastAPI app: lifespan wiring, error shape, static frontend."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from app.api.routes import api
from app.config import get_settings
from app.domain import models
from app.graph.builder import build_graph
from app.guardrails import GuardrailBlocked  # importing the package registers every guardrail
from app.logs import RequestIdMiddleware, log, request_id_var, setup_logging
from app.skills.loader import load_skills
from app.sources import http

# state models the checkpointer may read back (LangGraph will block unregistered types)
STATE_TYPES = [
    t for t in vars(models).values()
    if isinstance(t, type) and issubclass(t, BaseModel) and t.__module__ == models.__name__
]
STATIC = Path(__file__).resolve().parent.parent / "static"
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()  # fails fast on bad config
    setup_logging(settings.log_level)
    load_skills()  # fails fast on a malformed skill file
    Path(settings.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as saver:
        saver.serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
        app.state.checkpointer = saver
        app.state.graph = build_graph(saver)
        log(logger, "started", providers=settings.available_providers, mock_data=settings.mock_data)
        yield
    await http.close()


def _error(status: int, error: str, detail) -> JSONResponse:
    rid = request_id_var.get()
    return JSONResponse(status_code=status, content={"error": error, "detail": detail, "request_id": rid},
                        headers={"x-request-id": rid})


def create_app() -> FastAPI:
    app = FastAPI(title="Daily Brief", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestIdMiddleware)
    app.include_router(api)

    @app.exception_handler(GuardrailBlocked)
    async def _blocked(_: Request, exc: GuardrailBlocked):
        return _error(422, "guardrail_blocked", {"guard": exc.guard, "reason": exc.reason})

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError):
        return _error(422, "invalid_request",
                      [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()])

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log(logger, "unhandled error", logging.ERROR, error=type(exc).__name__)
        return _error(500, "internal_error", "something went wrong; see server logs with this request_id")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


app = create_app()

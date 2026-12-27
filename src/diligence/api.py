"""HTTP API and web interface."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import contracts
from .config import ROOT, Settings, get_settings
from .service import AgentService
from .store import RunStore

WEB = Path(__file__).parent / "web"
EVAL_RESULTS = ROOT / "evals" / "results.json"


class RunRequest(BaseModel):
    request: str = Field(min_length=3, max_length=500)


class CompanyChoice(BaseModel):
    siren: str = Field(pattern=r"^\d{9}$")


class Review(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


def create_app(settings: Settings | None = None, model: object = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO)
        await asyncio.to_thread(contracts.ensure_local, settings.contracts_path, settings.contracts_url)
        app.state.store = RunStore(settings.runs_db)
        app.state.store.fail_interrupted()
        app.state.agent = None
        if model is not None or settings.anthropic_api_key:
            app.state.agent = AgentService(settings, app.state.store)
            await app.state.agent.start(model)
        yield
        if app.state.agent:
            await app.state.agent.stop()

    app = FastAPI(title="Supplier diligence agent", version="1.0.0", lifespan=lifespan)

    def agent() -> AgentService:
        if app.state.agent is None:
            raise HTTPException(503, "The agent is not configured on this server.")
        return app.state.agent

    def waiting_run(run_id: str, status: str) -> dict:
        run = app.state.store.get(run_id)
        if run is None:
            raise HTTPException(404, "Unknown run.")
        if run["status"] != status:
            raise HTTPException(409, f"This run is {run['status']}, not {status}.")
        return run

    @app.get("/healthz")
    async def healthz() -> dict:
        ready = app.state.agent is not None
        return {"status": "ok", "agent_ready": ready, "tools": app.state.agent.tool_names if ready else []}

    @app.post("/api/runs", status_code=202)
    async def create_run(body: RunRequest, request: Request) -> dict:
        service, store = agent(), app.state.store
        client = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")
        if store.recent_runs(client) >= settings.runs_per_ip_per_hour:
            raise HTTPException(429, "Hourly limit reached for your address. Try again later.")
        if store.spent_today() >= settings.daily_budget_usd:
            raise HTTPException(429, "The daily budget of this public instance is used up. It resets at 00:00 UTC.")
        return {"id": service.submit(body.request, client)}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict:
        run = app.state.store.get(run_id)
        if run is None:
            raise HTTPException(404, "Unknown run.")
        return run

    @app.post("/api/runs/{run_id}/company", status_code=202)
    async def choose_company(run_id: str, body: CompanyChoice) -> dict:
        run = waiting_run(run_id, "awaiting_company")
        if body.siren not in {c["siren"] for c in run["payload"]["candidates"] or []}:
            raise HTTPException(422, "Pick one of the listed companies.")
        agent().resume(run_id, body.siren)
        return {"id": run_id}

    @app.post("/api/runs/{run_id}/review", status_code=202)
    async def review(run_id: str, body: Review) -> dict:
        waiting_run(run_id, "awaiting_approval")
        agent().resume(run_id, body.model_dump())
        return {"id": run_id}

    @app.get("/api/metrics")
    async def metrics() -> dict:
        return app.state.store.metrics()

    @app.get("/api/evals")
    async def evals() -> dict:
        if not EVAL_RESULTS.exists():
            raise HTTPException(404, "No evaluation has been published yet.")
        return json.loads(EVAL_RESULTS.read_text())

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(WEB / "dashboard.html")

    return app

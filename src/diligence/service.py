"""Runs the graph: owns the MCP session, the checkpointer and the run lifecycle."""

import asyncio
import logging
import sys
import time
import uuid
from contextlib import AsyncExitStack

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from .config import Settings
from .graph import build_graph, cost_usd, make_model
from .rules import WRITER, RuleWriter
from .store import RunStore

log = logging.getLogger(__name__)


def mcp_connection(settings: Settings) -> dict:
    env = {"DATA_DIR": str(settings.data_dir.resolve()), "AGENT_MODEL": settings.agent_model}
    if settings.anthropic_api_key:
        env["ANTHROPIC_API_KEY"] = settings.anthropic_api_key.get_secret_value()
    return {
        "supplier-diligence": {
            "transport": "stdio", "command": sys.executable, "args": ["-m", "diligence.mcp_server"], "env": env,
        }
    }


class AgentService:
    def __init__(self, settings: Settings, store: RunStore):
        self.settings, self.store = settings, store
        self._stack = AsyncExitStack()
        self._slots = asyncio.Semaphore(settings.max_concurrent_runs)
        self._tasks: set[asyncio.Task] = set()
        self.graph = None
        self.writer = settings.agent_model if settings.anthropic_api_key else WRITER
        self.tool_names: list[str] = []

    async def start(self, model: object = None) -> None:
        client = MultiServerMCPClient(mcp_connection(self.settings))
        session = await self._stack.enter_async_context(client.session("supplier-diligence"))
        tools = await load_mcp_tools(session)
        self.tool_names = [t.name for t in tools]
        saver = await self._stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_db))
        )
        if model is None:
            model = make_model(self.settings) if self.settings.anthropic_api_key else RuleWriter()
        self.graph = build_graph(model, tools, self.settings, saver)

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._stack.aclose()

    def submit(self, request: str, client: str) -> str:
        run_id = uuid.uuid4().hex
        self.store.create(run_id, client)
        self._spawn(run_id, {"request": request})
        return run_id

    def resume(self, run_id: str, value: object) -> None:
        self.store.update(run_id, status="running")
        self._spawn(run_id, Command(resume=value))

    def _spawn(self, run_id: str, graph_input: object) -> None:
        task = asyncio.create_task(self._execute(run_id, graph_input))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _execute(self, run_id: str, graph_input: object) -> None:
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 40}
        elapsed = self.store.get(run_id)["latency_s"]
        async with self._slots:
            started = time.monotonic()
            error = None
            try:
                async with asyncio.timeout(240):
                    async for _ in self.graph.astream(graph_input, config, stream_mode="updates"):
                        await self._save(run_id, config, "running", elapsed + time.monotonic() - started)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("run %s failed", run_id)
                error = "The run stopped because of an internal error or a timeout."
            await self._save(run_id, config, None, elapsed + time.monotonic() - started, error)

    async def _save(self, run_id: str, config: dict, status: str | None, latency: float, error: str | None = None):
        snapshot = await self.graph.aget_state(config)
        state = snapshot.values
        pending = next((i.value for t in snapshot.tasks for i in t.interrupts), None)
        if error:
            status = "failed"
        elif status is None:
            waiting = {"choose_company": "awaiting_company", "approve_memo": "awaiting_approval"}
            status = waiting[pending["type"]] if pending else state.get("status", "failed")
        issues = state.get("issues")
        self.store.update(
            run_id, status=status, latency_s=round(latency, 2), cost_usd=cost_usd(state.get("usage", [])),
            first_pass_issues=len(state["first_issues"]) if "first_issues" in state else None,
            final_issues=len(issues) if issues is not None else None,
            revisions=state.get("revisions"),
            tool_calls=sum(isinstance(m, ToolMessage) for m in state.get("messages", [])),
            payload={
                "writer": self.writer,
                "company": state.get("company"), "siren": state.get("siren"), "memo": state.get("memo"),
                "evidence": list(state.get("evidence", {}).values()), "issues": issues or [],
                "first_issues": state.get("first_issues", []), "trace": state.get("trace", []),
                "note": error or state.get("reviewer_note", ""),
                "candidates": pending.get("candidates") if pending else None,
            },
        )

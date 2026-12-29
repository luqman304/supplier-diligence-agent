import time

import pytest
from conftest import ScriptedModel, ai, memo
from fastapi.testclient import TestClient

from diligence import service
from diligence.api import create_app
from diligence.models import Intake


def wait(client, run_id, *statuses):
    for _ in range(100):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in statuses:
            return run
        time.sleep(0.05)
    raise AssertionError(run)


@pytest.fixture
def client(settings, contracts_file, make_tools, monkeypatch):
    """The real app and the real MCP subprocess; only the network-bound tools are replaced."""
    real = service.load_mcp_tools

    async def load(session):
        assert {t.name for t in await real(session)} == {
            "search_company", "get_company_profile", "get_legal_notices", "query_public_contracts", "web_search"}
        return make_tools()[0]

    monkeypatch.setattr(service, "load_mcp_tools", load)
    model = ScriptedModel([memo()] * 9)
    model.queues[Intake] *= 9
    model.research = [ai("DONE")] * 9
    with TestClient(create_app(settings, model)) as c:
        yield c


def test_full_lifecycle(client):
    run_id = client.post("/api/runs", json={"request": "Check Capgemini"}).json()["id"]
    run = wait(client, run_id, "awaiting_approval")
    assert run["final_issues"] == 0 and run["cost_usd"] > 0 and "client" not in run
    assert client.post(f"/api/runs/{run_id}/review", json={"approved": True}).status_code == 202
    assert wait(client, run_id, "approved")
    assert client.post(f"/api/runs/{run_id}/review", json={"approved": False}).status_code == 409
    metrics = client.get("/api/metrics").json()
    assert metrics["completed"] == 1 and metrics["final_clean"] == 1


def test_hourly_limit(client, settings):
    codes = [client.post("/api/runs", json={"request": "Check Capgemini"}).status_code
             for _ in range(settings.runs_per_ip_per_hour + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {202}


def test_daily_budget(client, settings):
    settings.daily_budget_usd = 0
    assert client.post("/api/runs", json={"request": "Check Capgemini"}).status_code == 429


def test_unknown_run_and_bad_input(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.post("/api/runs", json={"request": ""}).status_code == 422


def test_without_a_key_the_rules_write_a_checked_memo(settings, contracts_file, make_tools, monkeypatch):
    async def load(_):
        return make_tools()[0]

    monkeypatch.setattr(service, "load_mcp_tools", load)
    with TestClient(create_app(settings)) as c:
        assert c.get("/healthz").json()["writer"] == "rules"
        run_id = c.post("/api/runs", json={"request": "Is Capgemini a reliable supplier?"}).json()["id"]
        run = wait(c, run_id, "awaiting_approval")
        assert run["first_pass_issues"] == run["final_issues"] == run["cost_usd"] == 0
        assert run["payload"]["writer"] == "rules" and run["payload"]["memo"]["sections"]

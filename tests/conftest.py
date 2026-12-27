import json

import duckdb
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from diligence.config import Settings
from diligence.models import Claim, Intake, Memo, Section

SIREN = "330703844"


def ai(content="", calls=()):
    return AIMessage(
        content,
        tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)],
        usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
    )


class ScriptedModel:
    """Stands in for the LLM: replays research turns and structured outputs, and records what it was sent."""

    def __init__(self, memos, research=None, intake=None):
        standard = [(n, {"siren": SIREN}) for n in
                    ("get_company_profile", "get_legal_notices", "query_public_contracts")]
        self.research = list(research if research is not None else [ai(calls=standard), ai("DONE")])
        self.queues = {
            Intake: [intake or Intake(in_scope=True, refusal_reason="", company_query=SIREN, language="en", focus="")],
            Memo: list(memos),
        }
        self.sent = []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    async def ainvoke(self, messages):
        self.sent.append(messages)
        return self.research.pop(0)

    def with_structured_output(self, schema, **_):
        model = self

        class Runner:
            async def ainvoke(self, messages):
                model.sent.append(messages)
                return {"parsed": model.queues[schema].pop(0), "raw": ai(), "parsing_error": None}

        return Runner()


def evidence(insolvency=0, active=True):
    return {
        "get_company_profile": {"evidence_id": f"REG-{SIREN}", "source": "Registry", "url": "u", "data": {
            "name": "CAPGEMINI", "active": active, "created_on": "1984-09-19",
            "financials": [{"year": "2024", "revenue_eur": 22522000000, "net_income_eur": -4200000}]}},
        "get_legal_notices": {"evidence_id": f"BODACC-{SIREN}", "source": "BODACC", "url": "u", "data": {
            "insolvency_notice_count": insolvency,
            "insolvency_notices": [{"detail": "Jugement de liquidation judiciaire", "published_on": "2026-05-04"}]
            if insolvency else []}},
        "query_public_contracts": {"evidence_id": f"DECP-{SIREN}", "source": "DECP", "url": "u",
                                   "data": {"contracts": 145, "total_amount_eur": 1177470588}},
    }


@pytest.fixture
def make_tools():
    def make(responses=None, candidates=None, failing=()):
        responses = responses or evidence()
        calls = []

        def tool(name, reply):
            async def run(**kwargs):
                calls.append((name, kwargs))
                if name in failing:
                    raise RuntimeError("upstream 503")
                return json.dumps(reply)
            field = "query" if name in ("search_company", "web_search") else "siren"
            schema = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
            return StructuredTool(name=name, description=name, args_schema=schema, coroutine=run)

        found = candidates or [{"siren": SIREN, "name": "CAPGEMINI"}]
        tools = [tool("search_company", {"candidates": found}), *(tool(n, r) for n, r in responses.items())]
        return tools, calls
    return make


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, anthropic_api_key=None)


def memo(text="Revenue was 22.5 billion euros in 2024.", ids=(f"REG-{SIREN}",), recommendation="proceed"):
    return Memo(
        recommendation=recommendation,
        rationale=Claim(text="The company is active.", evidence_ids=[f"REG-{SIREN}"]),
        sections=[Section(title="Financial position", claims=[Claim(text=text, evidence_ids=list(ids))])],
        open_questions=[],
    )


@pytest.fixture
def contracts_file(tmp_path):
    path = tmp_path / "contracts.parquet"
    duckdb.sql(f"""copy (select * from (values
      ('{SIREN}','CAP','a','Paris','Audit',100000.0,null,'72','Open',1,12,date '2025-01-10',1),
      ('{SIREN}','CAP','b','Lyon','Run',250000.0,null,'72','Open',4,12,date '2026-02-11',2),
      ('{SIREN}','CAP','c','Lyon','Typo',99999999999.0,'aberrant','72','Open',null,12,date '2026-03-11',1),
      ('552081317','EDF','d','Nice','Power',5.0,null,'65','Open',2,12,date '2026-03-11',1))
      t(siren,supplier,contract_uid,buyer,subject,amount_eur,amount_anomaly,cpv,award_procedure,bids_received,
        duration_months,notified_on,co_suppliers)) to '{path}' (format parquet)""")
    return path

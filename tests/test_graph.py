from conftest import SIREN, ScriptedModel, ai, evidence, memo
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from diligence.graph import build_graph, cost_usd
from diligence.models import Intake

CONFIG = {"configurable": {"thread_id": "t"}}
BAD = "Revenue was 31 billion euros in 2024."


async def run(model, tools, settings):
    graph = build_graph(model, tools, settings, InMemorySaver())
    return graph, await graph.ainvoke({"request": "Check Capgemini"}, CONFIG)


async def test_clean_run_waits_for_a_person_then_finishes(make_tools, settings):
    tools, _ = make_tools()
    graph, state = await run(ScriptedModel([memo()]), tools, settings)
    assert "status" not in state and state["issues"] == []
    assert state["__interrupt__"][0].value["type"] == "approve_memo"
    final = await graph.ainvoke(Command(resume={"approved": True, "note": "ok"}), CONFIG)
    assert final["status"] == "approved"


async def test_invented_figure_is_sent_back_and_corrected(make_tools, settings):
    tools, _ = make_tools()
    model = ScriptedModel([memo(BAD), memo()])
    _, state = await run(model, tools, settings)
    assert state["revisions"] == 1 and state["issues"] == []
    assert state["first_issues"][0]["rule"] == "unsupported_figure"
    assert "unsupported_figure" in model.sent[-1][1].content


async def test_stubborn_model_has_its_claims_removed(make_tools, settings):
    tools, _ = make_tools()
    _, state = await run(ScriptedModel([memo(BAD)] * 3), tools, settings)
    assert state["memo"]["recommendation"] == "escalate" and state["issues"] == []
    assert BAD not in str(state["memo"]["sections"])


async def test_mandatory_sources_are_fetched_when_the_model_skips_them(make_tools, settings):
    tools, calls = make_tools()
    _, state = await run(ScriptedModel([memo()], research=[ai("DONE")]), tools, settings)
    assert {n for n, _ in calls} == {"search_company", "get_company_profile", "get_legal_notices"}
    assert state["issues"] == []


async def test_run_fails_closed_when_the_gazette_is_down(make_tools, settings):
    tools, _ = make_tools(failing={"get_legal_notices"})
    _, state = await run(ScriptedModel([memo()]), tools, settings)
    assert state["status"] == "failed" and "memo" not in state


async def test_tools_are_locked_to_the_resolved_company(make_tools, settings):
    tools, calls = make_tools()
    research = [ai(calls=[("get_company_profile", {"siren": "552081317"})]), ai("DONE")]
    await run(ScriptedModel([memo()], research=research), tools, settings)
    assert all(a.get("siren") in (None, SIREN) for _, a in calls)


async def test_tool_budget(make_tools, settings):
    tools, calls = make_tools()
    settings.max_tool_calls = 1
    await run(ScriptedModel([memo()]), tools, settings)
    assert [n for n, _ in calls].count("query_public_contracts") == 0


async def test_out_of_scope_request_calls_no_tool(make_tools, settings):
    tools, calls = make_tools()
    refused = Intake(in_scope=False, refusal_reason="Not a company.", company_query="", language="en", focus="")
    _, state = await run(ScriptedModel([], intake=refused), tools, settings)
    assert state["status"] == "refused" and calls == []


async def test_homonyms_are_put_to_the_user(make_tools, settings):
    names = [{"siren": "552081317", "name": "A"}, {"siren": SIREN, "name": "B"}]
    tools, _ = make_tools(candidates=names)
    intake = Intake(in_scope=True, refusal_reason="", company_query="Cap", language="en", focus="")
    graph, state = await run(ScriptedModel([memo()], intake=intake), tools, settings)
    assert state["__interrupt__"][0].value["type"] == "choose_company"
    state = await graph.ainvoke(Command(resume=SIREN), CONFIG)
    assert state["siren"] == SIREN and state["__interrupt__"][0].value["type"] == "approve_memo"


async def test_insolvent_supplier_never_ends_as_proceed(make_tools, settings):
    tools, _ = make_tools(evidence(insolvency=1))
    _, state = await run(ScriptedModel([memo()] * 3), tools, settings)
    assert state["memo"]["recommendation"] == "escalate"


def test_cost_includes_web_searches():
    usage = [{"model": "claude-haiku-5-5", "input_tokens": 1_000_000, "output_tokens": 0, "web_searches": 2}]
    assert round(cost_usd(usage), 4) == 0.12

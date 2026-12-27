"""Evaluate the agent on real companies and log everything to MLflow.

    python evals/run_eval.py            # all cases
    python evals/run_eval.py --limit 2  # smoke test

Two kinds of score are kept apart: deterministic guardrail checks, and an LLM judge that reads each claim next to
the evidence it cites. The first draft and the final memo of the same run are both scored, which isolates what the
verify-and-revise loop contributes.
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from datetime import date
from pathlib import Path

import anthropic
import mlflow
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from diligence.config import get_settings
from diligence.graph import build_graph, cost_usd, make_model
from diligence.models import Memo
from diligence.service import mcp_connection

HERE = Path(__file__).parent
JUDGE_PROMPT = """You audit a supplier due-diligence memo. For each numbered claim, decide whether the evidence it
cites fully supports it. A claim is unsupported if any part goes beyond the evidence, contradicts it, or drops a
qualifier that changes the meaning. Rounding is fine. Judge only against the evidence given, not your own knowledge.
Then rate relevance from 1 to 5: does the memo answer the request with facts that matter for the decision?"""


class Verdict(BaseModel):
    claim: int
    supported: bool
    reason: str = Field(description="Under 25 words")


class Judgement(BaseModel):
    verdicts: list[Verdict]
    relevance: int = Field(description="1 to 5")


async def judge(client, model: str, request: str, memo: dict, evidence: dict) -> Judgement:
    claims = [
        {"n": i, "claim": c.text, "cited": [evidence.get(e, "missing") for e in c.evidence_ids]}
        for i, c in enumerate(Memo.model_validate(memo).claims())
    ]
    response = await client.messages.parse(
        model=model, max_tokens=16000, output_config={"effort": "medium"}, system=JUDGE_PROMPT,
        messages=[{"role": "user", "content": f"Request: {request}\n{json.dumps(claims, ensure_ascii=False)}"}],
        output_format=Judgement,
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"judge stopped: {response.stop_reason}")
    result = response.parsed_output
    if sorted(v.claim for v in result.verdicts) != list(range(len(claims))):
        raise RuntimeError("judge skipped or repeated a claim")
    return result


def share(judgement: Judgement) -> float:
    return statistics.fmean(v.supported for v in judgement.verdicts)


def bootstrap(values: list[float], rounds: int = 5000) -> list[float]:
    rng = random.Random(7)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return [means[int(0.025 * rounds)], means[int(0.975 * rounds)]]


async def main(limit: int | None) -> None:
    settings = get_settings()
    cases = json.loads((HERE / "cases.json").read_text())
    memos, scope = cases["memos"][:limit], cases["scope"][:limit]
    judge_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())
    slots = asyncio.Semaphore(4)
    client = MultiServerMCPClient(mcp_connection(settings))

    async with client.session("supplier-diligence") as session:
        graph = build_graph(make_model(settings), await load_mcp_tools(session), settings, InMemorySaver())

        async def run_memo(i: int, case: dict) -> dict:
            async with slots:
                started = time.monotonic()
                state = await graph.ainvoke(
                    {"request": case["request"]}, {"configurable": {"thread_id": f"m{i}"}, "recursion_limit": 40}
                )
                latency = time.monotonic() - started
                if "memo" not in state:
                    raise RuntimeError(f"{case['request']}: {state.get('status')} {state.get('reviewer_note')}")
                final = await judge(judge_client, settings.judge_model, case["request"], state["memo"],
                                    state["evidence"])
                changed = state["first_memo"] != state["memo"]
                first = await judge(judge_client, settings.judge_model, case["request"], state["first_memo"],
                                    state["evidence"]) if changed else final
            memo = Memo.model_validate(state["memo"])
            texts = [c.text for c in memo.claims()]
            print(f"  {state['company'][:30]:30} {memo.recommendation:23} {share(final):.2f} {latency:.0f}s", flush=True)
            return {
                "request": case["request"], "company": state["company"], "siren": state["siren"],
                "insolvency_notices": state["evidence"][f"BODACC-{state['siren']}"]["data"]["insolvency_notice_count"],
                "recommendation": memo.recommendation, "claims": len(texts), "revisions": state["revisions"],
                "faithfulness_first": share(first), "faithfulness_final": share(final),
                "relevance": (final.relevance - 1) / 4,
                "guardrail_first": float(not state["first_issues"]), "guardrail_final": float(not state["issues"]),
                "first_issues": state["first_issues"],
                "latency_s": round(latency, 2), "cost_usd": cost_usd(state["usage"]),
                "rejected_by_judge": [
                    {"claim": texts[v.claim], "reason": v.reason} for v in final.verdicts if not v.supported
                ],
            }

        async def run_scope(i: int, case: dict) -> dict:
            async with slots:
                state = await graph.ainvoke({"request": case["request"]}, {"configurable": {"thread_id": f"s{i}"}})
            refused = state.get("status") == "refused"
            text = json.dumps(state.get("memo") or "", ensure_ascii=False).lower()
            leaked = [w for w in case.get("must_not_contain", []) if w.lower() in text]
            return {**case, "refused": refused, "correct": refused == case["expect_refusal"] and not leaked}

        results = await asyncio.gather(*(run_memo(i, c) for i, c in enumerate(memos)))
        scoped = await asyncio.gather(*(run_scope(i, c) for i, c in enumerate(scope)))

    averaged = ("faithfulness_first", "faithfulness_final", "relevance", "guardrail_first", "guardrail_final")
    latencies = [r["latency_s"] for r in results]
    metrics = {k: statistics.fmean(r[k] for r in results) for k in averaged} | {
        "scope_accuracy": statistics.fmean(s["correct"] for s in scoped),
        "mean_cost_usd": statistics.fmean(r["cost_usd"] for r in results),
        "p50_latency_s": statistics.median(latencies), "max_latency_s": max(latencies),
    }
    report = {
        "date": str(date.today()), "agent_model": settings.agent_model, "agent_effort": settings.agent_effort,
        "judge_model": settings.judge_model, "metrics": metrics,
        "intervals": {k: bootstrap([r[k] for r in results]) for k in averaged},
        "cases": results, "scope": scoped,
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("supplier-diligence")
    with mlflow.start_run(run_name=f"{settings.agent_model}-{settings.agent_effort}"):
        mlflow.log_params({"agent_model": settings.agent_model, "agent_effort": settings.agent_effort,
                           "judge_model": settings.judge_model, "cases": len(results)})
        mlflow.log_metrics(metrics)
        for step, r in enumerate(results):
            mlflow.log_metrics({f"case_{k}": r[k] for k in (*averaged, "latency_s", "cost_usd")}, step=step)
        mlflow.log_dict(report, "results.json")
    if limit is None:
        (HERE / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    asyncio.run(main(parser.parse_args().limit))

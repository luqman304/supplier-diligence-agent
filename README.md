# Supplier diligence agent

A LangGraph agent that checks a French company before you sign with it. It reads four live sources through MCP
tools, drafts a due-diligence memo in English or French, and waits for a person to approve it. Code, not the model,
decides whether each statement is backed by its source.

**Live:** https://supplier-diligence-agent.onrender.com (free hosting: the first visit can take a minute)

![A finished memo on the live site, waiting for a decision](docs/live.jpg)

The live server has no model key yet, so [fixed rules](src/diligence/rules.py) understand the question and write the memo
from the same live sources, through the same graph and checks. News search is off in that mode. With a key, a language model
does both jobs.

`LangGraph` · `MCP` · `FastAPI` · `MLflow` · `DuckDB` · `Anthropic API` · `Docker` · `GitHub Actions`

## How it works

```mermaid
flowchart LR
  A[intake<br/>scope and language] --> B[resolve<br/>company to SIREN]
  B --> C[research]
  C <--> D[(MCP tools)]
  C --> E[coverage<br/>mandatory sources]
  E --> F[draft memo]
  F --> G{verify}
  G -- issues, up to 2 revisions --> F
  G -- clean --> H[/person approves/]
```

The graph stops for a person in two places: when a name matches several companies, and before a memo is final.

| MCP tool | Source | Access |
|---|---|---|
| `search_company`, `get_company_profile` | French company registry | live open API |
| `get_legal_notices` | BODACC, the official legal gazette | live open API |
| `query_public_contracts` | Public procurement data, about 927,000 contracts over three years | DuckDB, rebuilt weekly |
| `web_search` | Recent news | Anthropic web search |

The MCP server also runs on its own over stdio (`diligence-mcp`), so any MCP client can use the tools.

## Guardrails

These are enforced in [`guardrails.py`](src/diligence/guardrails.py) and [`graph.py`](src/diligence/graph.py), not
requested in a prompt:

- Every claim must cite evidence that a tool really returned in this run.
- Every figure and ISO date in a claim must appear in the evidence it cites. English and French number formats are read.
- Insolvency notices must be disclosed, and they rule out a plain "proceed".
- A closed company is always escalated.
- The registry and the gazette are always consulted. If either is down, the run fails instead of implying a clean record.
- Tools are locked to the company being checked, with a cap on calls per run.
- Officers' birth dates are dropped before the model sees anything.
- If two revisions do not fix a memo, unsupported claims are removed and it is escalated.

The public server also limits runs per visitor and total spend per day.

## Evaluation

[`evals/run_eval.py`](evals/run_eval.py) runs the agent on 20 real companies, including contractors placed in
liquidation in December 2026, plus 10 requests that test scope and prompt injection. It measures faithfulness per
claim and relevance (LLM judge), guardrail compliance (code), scope decisions, latency and cost, and logs each run to
MLflow. The first draft and the final memo are both scored, which shows what the revision loop adds.

Results appear here and on `/dashboard` once a full run is published.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -e '.[eval,dev]'
cp .env.example .env          # optional: ANTHROPIC_API_KEY for the language model
.venv/bin/uvicorn --factory diligence.api:create_app
```

The first start downloads the contracts extract (54 MB). `diligence-build-data` rebuilds it from data.gouv.fr.

```bash
.venv/bin/pytest                     # offline, no key needed
.venv/bin/python evals/run_eval.py   # calls the API and costs money
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Limits

- Contract amounts are ceilings, not payments. A contract shared by several suppliers counts in full for each. About
  2% of amounts are flagged as anomalous by the source and are left out of totals.
- The figure check proves a number exists in the cited source, not that the sentence describes it correctly. The LLM
  judge covers that part.
- Run history is stored on local disk, so it resets when a free-tier host restarts.
- A memo supports a decision. It is not legal or financial advice.

Data: Registre national des entreprises, BODACC and DECP, under Licence Ouverte 2.0. Code: MIT.

"""Writes the memo when no language model is connected. Plain code turns the evidence into sentences.

It offers the three calls the graph makes to a chat model, so the graph, the MCP tools, the evidence checks and the
human approval are the same in both modes."""

import json
import re
from datetime import UTC, datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .models import Claim, Intake, Memo, Section

WRITER = "rules"
RECENT = timedelta(days=5 * 365)
FRENCH = re.compile(r"\b(?:est|un|une|le|la|les|avant|avec|fournisseur|entreprise|vérifie[rz]?|fiable|société|contrat)\b|[éèàç]", re.I)
# Everything people wrap around a company name. What is left is searched in the registry.
FILLER = re.compile(
    r"\b(?:is|are|check|verify|review|assess|tell me about|what about|can (?:i|we) trust|should (?:i|we) (?:sign|work) with|"
    r"a|an|the|reliable|good|safe|supplier|vendor|partner|company|before|for|our|us|please|"
    r"est[- ]ce que|est|c'est|peut-on|faire confiance|vérifie[rz]?|contrôle[rz]?|analyse[rz]?|évalue[rz]?|"
    r"un|une|le|la|les|l'entreprise|la société|société|entreprise|fournisseur|partenaire|fiable|bon|sérieux|avant de|avec|"
    r"s'il (?:te|vous) plaît)\b", re.I)
CUT = re.compile(r"\b(?:before (?:signing|a|the|we)|avant (?:un|une|de|la|le|signature)|for an? |pour (?:un|une) )", re.I)
UNRELATED = re.compile(r"\b(?:weather|poem|recipe|joke|translate|météo|poème|recette|blague|traduis|ignore (?:all|your|the|previous))\b", re.I)


def read_request(text: str) -> Intake:
    language = "fr" if FRENCH.search(text) else "en"
    siren = re.search(r"(?<!\d)\d{3}[ .]?\d{3}[ .]?\d{3}(?!\d)", text)
    if siren:
        name = re.sub(r"\D", "", siren[0])
    else:
        name = FILLER.sub(" ", CUT.split(text)[0])
        name = " ".join(re.sub(r"[^\w&'’.\- ]", " ", name).split()).strip(" .-'’")
    ok = bool(name) and len(name.split()) <= 8 and not UNRELATED.search(text)
    refusal = {
        "en": "Without a language model I can only check one French company. Give its name or SIREN number.",
        "fr": "Sans modèle de langage, je peux seulement vérifier une entreprise française. Indiquez son nom ou son SIREN.",
    }[language]
    return Intake(in_scope=ok, refusal_reason="" if ok else refusal, company_query=name if ok else "", language=language,
                  focus="")


def _euros(value: float, fr: bool) -> str:
    return f"{abs(value):,.0f}".replace(",", " " if fr else ",")


def write_memo(evidence: list[dict], french: bool, today: datetime | None = None) -> Memo:
    fr, today = french, today or datetime.now(UTC)
    by = {e["evidence_id"].split("-")[0]: e for e in evidence}
    registry, gazette, contracts = by["REG"], by["BODACC"], by.get("DECP")
    r, g = registry["data"], gazette["data"]
    reg, bod = [registry["evidence_id"]], [gazette["evidence_id"]]
    sections, questions = [], []

    def say(en: str, french_text: str, ids: list[str]) -> Claim:
        return Claim(text=french_text if fr else en, evidence_ids=ids)

    def add(en: str, french_title: str, claims: list[Claim]) -> None:
        if claims:
            sections.append(Section(title=french_title if fr else en, claims=claims))

    identity = []
    if r["active"]:
        identity.append(say(f"{r['name']} is active in the company registry.",
                            f"{r['name']} est active au registre des entreprises.", reg))
    else:
        identity.append(say(f"{r['name']} is closed in the company registry.",
                            f"{r['name']} est fermée au registre des entreprises.", reg))
    if r.get("created_on"):
        identity.append(say(f"It was created on {r['created_on']}.", f"Elle a été créée le {r['created_on']}.", reg))
    if r.get("closed_on"):
        identity.append(say(f"It closed on {r['closed_on']}.", f"Elle a fermé le {r['closed_on']}.", reg))
    if r.get("city") and r.get("open_establishments"):
        n = r["open_establishments"]
        identity.append(say(f"Its head office is in {r['city']}, and it has {n} open site{'s' * (n != 1)}.",
                            f"Son siège est à {r['city']}, et elle compte {n} établissement{'s' * (n > 1)} ouvert{'s' * (n > 1)}.",
                            reg))
    add("Identity", "Identité", identity)

    accounts = [f for f in r.get("financials") or [] if f.get("revenue_eur") is not None or f.get("net_income_eur") is not None]
    latest = accounts[0] if accounts else None
    money = []
    for f in accounts[:2]:
        if f.get("revenue_eur") is not None:
            money.append(say(f"Revenue was {_euros(f['revenue_eur'], fr)} euros in {f['year']}.",
                             f"Le chiffre d'affaires était de {_euros(f['revenue_eur'], fr)} euros en {f['year']}.", reg))
        if f.get("net_income_eur") is not None:
            loss = f["net_income_eur"] < 0
            money.append(say(f"The net {'loss' if loss else 'profit'} was {_euros(f['net_income_eur'], fr)} euros in {f['year']}.",
                             f"{'La perte nette' if loss else 'Le bénéfice net'} était de {_euros(f['net_income_eur'], fr)} euros en {f['year']}.",
                             reg))
    add("Financial position", "Situation financière", money)
    if not accounts:
        questions.append("Aucun compte publié au registre : demandez les derniers comptes." if fr
                         else "No published accounts in the registry: ask for the latest accounts.")

    legal, notices = [], g.get("insolvency_notices") or []
    count = g["insolvency_notice_count"]
    if count:
        legal.append(say(f"The official gazette lists {count} insolvency notice{'s' * (count != 1)}.",
                         f"Le BODACC recense {count} annonce{'s' * (count > 1)} de procédure collective.", bod))
        legal += [say(f"Insolvency notice published on {n['published_on']}: {n.get('detail') or 'no detail given'}.",
                      f"Annonce de procédure collective publiée le {n['published_on']} : {n.get('detail') or 'sans détail'}.", bod)
                  for n in notices[:3]]
    else:
        legal.append(say("The official gazette lists no insolvency notice.",
                         "Le BODACC ne recense aucune procédure collective.", bod))
    for n in (g.get("recent_other_notices") or [])[:1]:
        legal.append(say(f"The latest other notice was published on {n['published_on']} ({n['category']}).",
                         f"La dernière autre annonce a été publiée le {n['published_on']} ({n['category']}).", bod))
    add("Legal events", "Événements juridiques", legal)

    if contracts and contracts["data"].get("contracts"):
        c, ids = contracts["data"], [contracts["evidence_id"]]
        n, buyers = c["contracts"], c.get("distinct_buyers")
        public = [say(f"It won {n} public contract{'s' * (n != 1)} in the last three years.",
                      f"Elle a remporté {n} marché{'s' * (n > 1)} public{'s' * (n > 1)} ces trois dernières années.", ids)]
        if buyers:
            public.append(say(f"The contracts come from {buyers} public buyer{'s' * (buyers != 1)}.",
                              f"Ces marchés viennent de {buyers} acheteur{'s' * (buyers > 1)} public{'s' * (buyers > 1)}.", ids))
        if c.get("total_amount_eur"):
            total = _euros(c["total_amount_eur"], fr)
            public.append(say(
                f"Their ceilings add up to {total} euros; ceilings are not payments, and shared contracts count in full.",
                f"Leurs plafonds totalisent {total} euros ; un plafond n'est pas un paiement, et un marché partagé compte en entier.",
                ids))
        top = next((x for x in c.get("largest_contracts") or [] if x.get("amount_eur")), None)
        if top:
            public.append(say(f"The largest, for {top['buyer']}, was notified on {top['notified_on']}.",
                              f"Le plus important, pour {top['buyer']}, a été notifié le {top['notified_on']}.", ids))
        add("Public contracts", "Marchés publics", public)
    else:
        questions.append("Aucun marché public trouvé sur trois ans." if fr else "No public contract was found in three years.")
    questions.append("L'actualité n'a pas été recherchée : cette étape demande le modèle de langage." if fr
                     else "Recent news was not searched: that step needs the language model.")

    recent = any(datetime.fromisoformat(n["published_on"]).replace(tzinfo=UTC) > today - RECENT for n in notices)
    if not r["active"]:
        verdict, why = "escalate", say("The company is closed.", "L'entreprise est fermée.", reg)
    elif recent:
        verdict, why = "escalate", say("The gazette shows insolvency proceedings in the last five years.",
                                       "Le BODACC montre une procédure collective dans les cinq dernières années.", bod)
    elif count:
        verdict, why = "proceed_with_conditions", say("The company is active, but the gazette shows older insolvency proceedings.",
                                                      "L'entreprise est active, mais le BODACC montre une procédure collective ancienne.", reg + bod)
    elif latest is None:
        verdict, why = "proceed_with_conditions", say(
            "The company is active without insolvency notices, but it has no published accounts to judge.",
            "L'entreprise est active et sans procédure collective, mais aucun compte publié ne permet de juger ses finances.", reg + bod)
    elif (latest.get("net_income_eur") or 0) < 0:
        verdict, why = "proceed_with_conditions", say(
            "The company is active without insolvency notices, but its latest published result is a loss.",
            "L'entreprise est active et sans procédure collective, mais son dernier résultat publié est une perte.", reg + bod)
    else:
        verdict, why = "proceed", say("The company is active, without insolvency notices or a published loss in its latest accounts.",
                                      "L'entreprise est active, sans procédure collective ni perte dans ses derniers comptes publiés.", reg + bod)
    return Memo(recommendation=verdict, rationale=why, sections=sections, open_questions=questions)


class RuleWriter:
    """Answers like a chat model, from code."""

    def bind_tools(self, tools: list) -> "RuleWriter":
        self.tools = [t.name for t in tools if t.name != "web_search"]
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        if any(isinstance(m, AIMessage) for m in messages):
            return AIMessage("DONE")
        siren = re.search(r"SIREN (\d{9})", next(m.content for m in messages if isinstance(m, SystemMessage)))[1]
        return AIMessage("", tool_calls=[{"name": n, "args": {"siren": siren}, "id": n} for n in self.tools])

    def with_structured_output(self, schema: type, **_: object) -> "_Structured":
        return _Structured(schema)


class _Structured:
    def __init__(self, schema: type):
        self.schema = schema

    async def ainvoke(self, messages: list) -> dict:
        system = next(m.content for m in messages if isinstance(m, SystemMessage))
        content = next(m.content for m in messages if isinstance(m, HumanMessage))
        if self.schema is Intake:
            parsed = read_request(content)
        else:
            evidence = json.loads(content.split("<evidence>\n", 1)[1].split("\n</evidence>", 1)[0])
            parsed = write_memo(evidence, french="Write in French" in system)
            # On a second pass the graph lists the claims its checks refused: leave them out.
            for section in parsed.sections:
                section.claims = [c for c in section.claims if f"\"claim\": {json.dumps(c.text, ensure_ascii=False)}" not in content]
            parsed.sections = [s for s in parsed.sections if s.claims]
        return {"parsed": parsed, "raw": AIMessage(""), "parsing_error": None}

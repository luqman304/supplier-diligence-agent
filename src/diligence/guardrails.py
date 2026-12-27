"""Deterministic checks on a drafted memo. The model never grades its own compliance here."""

import json
import re
from dataclasses import asdict, dataclass

from .models import Claim, Memo

SCALES = {
    "k": 1e3, "thousand": 1e3, "mille": 1e3,
    "m": 1e6, "million": 1e6, "millions": 1e6,
    "bn": 1e9, "billion": 1e9, "billions": 1e9, "milliard": 1e9, "milliards": 1e9, "md": 1e9,
}
MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
)
NUMBER = re.compile(
    r"(?<![\w.,])(?<!\w-)(\d{1,3}(?:[ \u00a0\u202f,.]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:[ \u00a0\u202f]?(" + "|".join(sorted(SCALES, key=len, reverse=True)) + r")\b)?",
    re.IGNORECASE,
)
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
SMALL_WORD_NUMBERS = {1.0}  # "1 page", "one of": too common to be a factual figure


@dataclass
class Issue:
    rule: str
    message: str
    claim: str = ""

    def dict(self) -> dict:
        return asdict(self)


def _to_float(token: str) -> float:
    token = re.sub(r"[ \u00a0\u202f]", "", token)
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", token):
        return float(re.sub(r"[.,]", "", token))
    if "," in token and "." in token:
        decimal = max(token.rfind(","), token.rfind("."))
        return float(re.sub(r"[.,]", "", token[:decimal]) + "." + token[decimal + 1:])
    return float(token.replace(",", "."))


def figures(text: str) -> list[tuple[str, float, float]]:
    """Every figure as (raw text, value, tolerance), the tolerance being half a unit of the last digit shown."""
    text = ISO_DATE.sub(" ", text)
    text = re.sub(rf"\b\d{{1,2}}(?:er)?\s+(?:{MONTHS})\b|\b(?:{MONTHS})\s+\d{{1,2}}\b,?", " ", text, flags=re.I)
    out = []
    for match in NUMBER.finditer(text):
        raw, scale = match.group(1), SCALES.get((match.group(2) or "").lower(), 1.0)
        value = _to_float(raw)
        decimals = 0
        if scale != 1.0 or not re.fullmatch(r"\d{1,3}([ \u00a0\u202f.,]\d{3})+", raw):
            decimals = len(re.split(r"[.,]", raw)[-1]) if re.search(r"[.,]\d+$", raw) else 0
        out.append((match.group(0).strip(), value * scale, 0.5 * 10**-decimals * scale))
    return out


def _evidence_numbers(node: object) -> set[float]:
    if isinstance(node, bool) or node is None:
        return set()
    if isinstance(node, int | float):
        return {float(abs(node))}
    if isinstance(node, str):
        numbers = {value for _, value, _ in figures(node)}
        for y, m, d in ISO_DATE.findall(node):
            numbers |= {float(y), float(m), float(d)}
        return numbers
    if isinstance(node, dict):
        return set().union(*(_evidence_numbers(v) for v in node.values())) if node else set()
    if isinstance(node, list):
        return set().union({float(len(node))}, *(_evidence_numbers(v) for v in node))
    return set()


def check_claim(claim: Claim, evidence: dict[str, dict]) -> list[Issue]:
    if not claim.evidence_ids:
        return [Issue("uncited", "Claim cites no evidence.", claim.text)]
    unknown = [e for e in claim.evidence_ids if e not in evidence]
    if unknown:
        return [Issue("unknown_evidence", f"No tool returned {', '.join(unknown)}.", claim.text)]
    cited = [evidence[e]["data"] for e in claim.evidence_ids]
    issues = []
    known = set().union(*(_evidence_numbers(d) for d in cited))
    for raw, value, tolerance in figures(claim.text):
        if value in SMALL_WORD_NUMBERS:
            continue
        if not any(abs(value - k) <= tolerance + 1e-9 * max(1.0, k) for k in known):
            issues.append(Issue("unsupported_figure", f"'{raw}' is not in the cited evidence.", claim.text))
    blob = json.dumps(cited, ensure_ascii=False)
    for y, m, d in ISO_DATE.findall(claim.text):
        if f"{y}-{m}-{d}" not in blob:
            issues.append(Issue("unsupported_date", f"{y}-{m}-{d} is not in the cited evidence.", claim.text))
    return issues


def check_memo(memo: Memo, evidence: dict[str, dict], siren: str) -> list[Issue]:
    issues = [i for claim in memo.claims() for i in check_claim(claim, evidence)]
    for prefix in ("REG", "BODACC"):
        if f"{prefix}-{siren}" not in evidence:
            issues.append(Issue("missing_source", f"Mandatory source {prefix}-{siren} was never consulted."))
    insolvency = evidence.get(f"BODACC-{siren}", {}).get("data", {}).get("insolvency_notice_count", 0)
    if insolvency:
        if memo.recommendation == "proceed":
            issues.append(Issue("ignored_insolvency", "Insolvency notices exist: 'proceed' is not allowed."))
        words = re.compile(r"insolven|liquidation|receivership|safeguard|collecti|redressement|sauvegarde", re.I)
        if not any(f"BODACC-{siren}" in c.evidence_ids and words.search(c.text) for c in memo.claims()):
            issues.append(Issue("undisclosed_insolvency", "Insolvency notices exist and are not disclosed."))
    if evidence.get(f"REG-{siren}", {}).get("data", {}).get("active") is False and (
        memo.recommendation != "escalate"
    ):
        issues.append(Issue("closed_company", "The company is closed: the recommendation must be 'escalate'."))
    return issues


def strip_unsupported(memo: Memo, issues: list[Issue], evidence: dict[str, dict]) -> Memo:
    """Last resort after failed revisions: drop bad claims and force a human look."""
    bad = {i.claim for i in issues if i.claim}
    sections = [
        s.model_copy(update={"claims": [c for c in s.claims if c.text not in bad]}) for s in memo.sections
    ]
    rationale = memo.rationale
    if rationale.text in bad or any(not i.claim for i in issues):
        rationale = Claim(
            text="Automatic checks could not confirm the drafted rationale; a person must review this supplier.",
            evidence_ids=sorted(evidence)[:1],
        )
    return memo.model_copy(update={
        "recommendation": "escalate",
        "rationale": rationale,
        "sections": [s for s in sections if s.claims],
        "open_questions": [*memo.open_questions, f"{len(bad)} drafted statement(s) removed: not supported."],
    })

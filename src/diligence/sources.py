"""Clients for the open company registry and the official legal gazette (BODACC)."""

import json
import re

import httpx

REGISTRY_URL = "https://recherche-entreprises.api.gouv.fr/search"
BODACC_URL = (
    "https://bodacc-datadila.opendatasoft.com/api/explore/v2.1/catalog/datasets/annonces-commerciales/records"
)
COMPANY_SIZES = {"GE": "large enterprise", "ETI": "mid-sized enterprise", "PME": "small or medium enterprise"}


class SourceError(RuntimeError):
    """An upstream source could not answer. Never treated as 'nothing found'."""


def valid_siren(value: str) -> bool:
    """SIREN numbers are nine digits with a Luhn checksum."""
    if not re.fullmatch(r"\d{9}", value):
        return False
    digits = [int(c) for c in reversed(value)]
    return sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)) % 10 == 0


async def _get(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    last: Exception | None = None
    for _ in range(3):
        try:
            response = await client.get(url, params=params, timeout=15)
            if response.status_code == 429 or response.status_code >= 500:
                last = SourceError(f"HTTP {response.status_code}")
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
    raise SourceError(f"{httpx.URL(url).host} unavailable: {last}")


def _summary(r: dict) -> dict:
    seat = r.get("siege") or {}
    return {
        "siren": r["siren"],
        "name": r.get("nom_complet"),
        "active": r.get("etat_administratif") == "A",
        "city": seat.get("libelle_commune"),
        "created_on": r.get("date_creation"),
        "size": COMPANY_SIZES.get(r.get("categorie_entreprise") or "", "not published"),
    }


async def search_companies(client: httpx.AsyncClient, query: str, limit: int = 5) -> list[dict]:
    body = await _get(client, REGISTRY_URL, {"q": query, "per_page": limit, "page": 1})
    return [_summary(r) for r in body["results"]]


async def company_profile(client: httpx.AsyncClient, siren: str) -> dict | None:
    body = await _get(client, REGISTRY_URL, {"q": siren, "per_page": 1, "page": 1})
    match = next((r for r in body["results"] if r["siren"] == siren), None)
    if match is None:
        return None
    seat, extra = match.get("siege") or {}, match.get("complements") or {}
    return {
        **_summary(match),
        "closed_on": match.get("date_fermeture"),
        "address": seat.get("adresse"),
        "activity_code": match.get("activite_principale"),
        "legal_form_code": match.get("nature_juridique"),
        "open_establishments": match.get("nombre_etablissements_ouverts"),
        "financials": [
            {"year": year, "revenue_eur": f.get("ca"), "net_income_eur": f.get("resultat_net")}
            for year, f in sorted((match.get("finances") or {}).items(), reverse=True)
        ],
        # Data minimisation: roles and names only. Birth dates in the source never leave this function.
        "officers": [
            {
                "name": " ".join(filter(None, [d.get("prenoms"), d.get("nom")])) or d.get("denomination"),
                "role": d.get("qualite"),
            }
            for d in (match.get("dirigeants") or [])[:8]
        ],
        "certifications": [k for k in ("est_qualiopi", "est_rge", "est_ess") if extra.get(k)],
    }


async def _notices(client: httpx.AsyncClient, where: str, limit: int) -> dict:
    return await _get(client, BODACC_URL, {"where": where, "order_by": "dateparution desc", "limit": limit})


async def legal_notices(client: httpx.AsyncClient, siren: str) -> dict:
    """Insolvency notices are fetched separately so routine filings can never push them out of the window."""
    insolvency = await _notices(
        client, f'registre="{siren}" and familleavis in ("collective","conciliation")', 10
    )
    other = await _notices(
        client, f'registre="{siren}" and not (familleavis in ("collective","conciliation"))', 6
    )

    def parse(record: dict) -> dict:
        def field(name: str) -> dict:
            value = record.get(name)
            return json.loads(value) if isinstance(value, str) else (value or {})

        ruling, deposit = field("jugement"), field("depot")
        return {
            "id": record["id"],
            "published_on": record["dateparution"],
            "category": record["familleavis_lib"],
            "detail": ruling.get("nature") or deposit.get("typeDepot"),
            "ruling_date": ruling.get("date"),
            "accounts_closed_on": deposit.get("dateCloture"),
            "court": record.get("tribunal"),
            "url": record.get("url_complete"),
        }

    return {
        "insolvency_notice_count": insolvency["total_count"],
        "insolvency_notices": [parse(r) for r in insolvency["results"]],
        "other_notice_count": other["total_count"],
        "recent_other_notices": [parse(r) for r in other["results"]],
    }

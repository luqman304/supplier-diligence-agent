"""Public procurement contracts: build a compact local copy and query it.

Source: "Données essentielles de la commande publique consolidées" on data.gouv.fr (3.4M rows, 280 MB).
The build keeps three years of current contract versions, one row per (supplier, contract), sorted by SIREN so
a lookup reads a single row group.
"""

import json
import logging
import shutil
import urllib.request
from pathlib import Path

import duckdb

from .config import get_settings

log = logging.getLogger(__name__)

DATASET_API = "https://www.data.gouv.fr/api/1/datasets/608c055b35eb4e6ee20eb325/"
DATASET_PAGE = "https://www.data.gouv.fr/datasets/608c055b35eb4e6ee20eb325/"

BUILD_SQL = """
copy (
  select left(titulaire_id, 9)          as siren,
         any_value(titulaire_nom)       as supplier,
         uid                            as contract_uid,
         any_value(acheteur_nom)        as buyer,
         any_value(left(objet, 300))    as subject,
         any_value(montant)             as amount_eur,
         any_value(montant_anomalie)    as amount_anomaly,
         any_value(codeCPV)             as cpv,
         any_value(procedure)           as award_procedure,
         any_value(offresRecues)        as bids_received,
         any_value(dureeMois)           as duration_months,
         max(dateNotification)          as notified_on,
         count(*) over (partition by uid) as co_suppliers
  from read_parquet('{source}')
  where donneesActuelles
    and titulaire_typeIdentifiant = 'SIRET' and length(titulaire_id) = 14
    and dateNotification between current_date - interval 3 year and current_date
  group by left(titulaire_id, 9), uid
  order by siren, notified_on desc
) to '{target}' (format parquet, compression zstd, row_group_size 20000)
"""


MIN_ROWS = 500_000  # a smaller extract means the source or the schema changed


def source_url() -> str:
    with urllib.request.urlopen(DATASET_API, timeout=30) as response:
        resources = json.load(response)["resources"]
    return next(r["url"] for r in resources if r["title"] == "decp.parquet")


def build(target: Path, source: str | None = None) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    source = source or source_url()
    if source.startswith("http"):
        con.execute("install httpfs; load httpfs")
    con.execute(BUILD_SQL.format(source=source, target=target))
    return con.execute("select count(*) from read_parquet(?)", [str(target)]).fetchone()[0]


def ensure_local(path: Path, url: str) -> None:
    """Download the published extract on first start."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    partial.rename(path)
    log.info("downloaded contracts extract (%.0f MB)", path.stat().st_size / 1e6)


def supplier_contracts(path: Path, siren: str, limit: int = 5) -> dict:
    """Totals for one supplier plus its largest reliable contracts.

    Rows the source flags as amount anomalies are counted but excluded from every sum, because some of them
    are off by several orders of magnitude.
    """
    con = duckdb.connect(config={"memory_limit": "128MB", "threads": "1"})
    try:
        con.execute("create view c as select * from read_parquet('" + str(path).replace("'", "''") + "')")
        total, flagged, amount, buyers, first, last, shared, single = con.execute(
            """select count(*), count(*) filter (amount_anomaly is not null),
                      sum(amount_eur) filter (amount_anomaly is null), count(distinct buyer),
                      min(notified_on), max(notified_on), count(*) filter (co_suppliers > 1),
                      count(*) filter (bids_received = 1)
               from c where siren = ?""",
            [siren],
        ).fetchone()
        rows = con.execute(
            """select contract_uid, buyer, subject, amount_eur, notified_on, bids_received
               from c where siren = ? and amount_anomaly is null
               order by amount_eur desc nulls last limit ?""",
            [siren, limit],
        ).fetchall()
        top_buyers = con.execute(
            """select buyer, count(*), sum(amount_eur) from c where siren = ? and amount_anomaly is null
               group by 1 order by 3 desc nulls last limit 3""",
            [siren],
        ).fetchall()
    finally:
        con.close()
    return {
        "contracts": total,
        "excluded_amount_anomalies": flagged,
        "total_amount_eur": round(amount) if amount else 0,
        "distinct_buyers": buyers,
        "first_notified": str(first) if first else None,
        "last_notified": str(last) if last else None,
        "contracts_shared_with_other_suppliers": shared,
        "single_bid_contracts": single,
        "top_buyers": [
            {"buyer": b, "contracts": n, "amount_eur": round(a) if a else None} for b, n, a in top_buyers
        ],
        "largest_contracts": [
            {
                "uid": u, "buyer": b, "subject": s, "amount_eur": round(a) if a else None,
                "notified_on": str(d), "bids_received": n,
            }
            for u, b, s, a, d, n in rows
        ],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    target = get_settings().contracts_path
    rows = build(target)
    if rows < MIN_ROWS:
        target.unlink()
        raise SystemExit(f"Only {rows:,} contracts were extracted, expected at least {MIN_ROWS:,}. Nothing kept.")
    print(f"{rows:,} contracts written to {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

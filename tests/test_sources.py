import json

import httpx
import pytest
import respx
from conftest import SIREN

from diligence import contracts, sources
from diligence.config import Settings
from diligence.contracts import supplier_contracts


def test_siren_checksum():
    assert sources.valid_siren(SIREN) and sources.valid_siren("552081317")
    assert not sources.valid_siren("330703845") and not sources.valid_siren("abc")


def test_contract_totals_exclude_amount_anomalies(contracts_file):
    result = supplier_contracts(contracts_file, SIREN)
    assert (result["contracts"], result["excluded_amount_anomalies"]) == (3, 1)
    assert result["total_amount_eur"] == 350000 and result["single_bid_contracts"] == 1
    assert [c["uid"] for c in result["largest_contracts"]] == ["b", "a"]


def test_unknown_supplier_has_no_contracts(contracts_file):
    assert supplier_contracts(contracts_file, "443061841")["contracts"] == 0


@respx.mock
async def test_profile_drops_birth_dates():
    respx.get(sources.REGISTRY_URL).mock(return_value=httpx.Response(200, json={"results": [{
        "siren": SIREN, "nom_complet": "CAP", "etat_administratif": "A", "finances": {"2024": {"ca": 5}},
        "dirigeants": [{"nom": "X", "prenoms": "Y", "date_de_naissance": "1960-07", "qualite": "DG"}]}]}))
    async with httpx.AsyncClient() as client:
        profile = await sources.company_profile(client, SIREN)
    assert profile["officers"] == [{"name": "Y X", "role": "DG"}] and "1960" not in json.dumps(profile)


@respx.mock
async def test_outage_is_an_error_not_an_empty_result():
    respx.get(sources.BODACC_URL).mock(return_value=httpx.Response(503))
    async with httpx.AsyncClient() as client:
        with pytest.raises(sources.SourceError):
            await sources.legal_notices(client, SIREN)


def test_a_truncated_extract_is_never_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "get_settings", lambda: Settings(_env_file=None, data_dir=tmp_path))
    monkeypatch.setattr(contracts, "build", lambda target: target.write_bytes(b"x"))
    with pytest.raises(SystemExit):
        contracts.main()
    assert not (tmp_path / "contracts.parquet").exists()

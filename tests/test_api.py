"""L'API et le moteur de scénarios sur un petit magasin inventé, sans modèle de langage."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
from src.assistant import Assistant
from src.dist import cdf_grid
from src.scenario import Engine


@pytest.fixture
def client(tmp_path, monkeypatch):
    n = 40
    items = np.array([f"FOODS_3_{i:03d}" for i in range(20)] + [f"HOUSEHOLD_1_{i:03d}" for i in range(20)])
    mean = np.linspace(2, 12, n)[:, None].repeat(4, 1)
    np.savez(tmp_path / "s.npz", items=items, dept=np.array([i[:-4] for i in items]), F=cdf_grid("nb", mean, np.full((n, 4), .3), np.ones((n, 4), int)),
             stock=np.full(n, 6.0), price=np.full(n, 3.0), unit=np.ones(n, int), food=np.arange(n) < 20, week="2016-05-14")
    e = Engine(tmp_path / "s.npz")
    monkeypatch.setattr(main, "engine", lambda: e)
    monkeypatch.setattr(main, "assistant", lambda: Assistant(e, model_path="absent"))
    return TestClient(main.app)


def test_no_change_changes_nothing(client):
    r = client.post("/scenario", json={}).json()
    assert r["order_units"]["before"] == r["order_units"]["after"]
    assert r["demand"]["before"] == pytest.approx(r["demand"]["after"])


def test_price_cut_sells_more_but_earns_less(client):
    r = client.post("/scenario", json=dict(target="FOODS_3", price_pct=-10)).json()
    assert r["products"] == 20
    assert r["demand"]["after"] > r["demand"]["before"] and r["margin"]["after"] < r["margin"]["before"]
    assert r["demand"]["range"][0] <= r["demand"]["after"] <= r["demand"]["range"][1]


def test_budget_cut_is_respected(client):
    r = client.post("/scenario", json=dict(budget_pct=-40)).json()
    assert r["spend"]["after"] <= .6 * r["spend"]["before"] + 1e-6 and r["budget_value"] > 0


def test_margin_question_compares_with_today(client):
    r = client.post("/scenario", json=dict(margin=60)).json()
    assert r["order_units"]["after"] > r["order_units"]["before"]          # une rupture coûte plus cher : on stocke plus


def test_bad_requests(client):
    assert client.post("/scenario", json=dict(price_pct=-80)).status_code == 422
    assert client.post("/scenario", json=dict(target="VINS")).status_code == 404
    assert client.post("/ask", json=dict(question="x")).status_code == 422


def test_ask_without_llm(client):
    a = client.post("/ask", json=dict(question="Et si je baisse le prix de FOODS_3 de 10 % ?")).json()
    assert a["ok"] and a["result"]["scenario"]["price_pct"] == -10
    assert "ventes attendues montent" in a["message"] and "marge brute attendue baisse" in a["message"]
    assert not client.post("/ask", json=dict(question="Quel temps fait-il ?")).json()["ok"]
    assert not client.post("/ask", json=dict(question="Et si le prix de FOODS_3 baisse de 90 % ?")).json()["ok"]

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKET_DB", str(tmp_path / "test.db"))
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("text,expected", [
    ("I was charged twice, please refund", "billing"),
    ("The app crashes with an error", "technical"),
    ("I forgot my password", "account"),
    ("My parcel has not been delivered", "delivery"),
])
def test_classification(client, text, expected):
    res = client.post("/tickets", json={"text": text})
    assert res.status_code == 201
    assert res.json()["category"] == expected


@pytest.mark.parametrize("text", ["", "     ", "hi", "x" * 2001])
def test_rejects_bad_input(client, text):
    assert client.post("/tickets", json={"text": text}).status_code == 422


def test_list_filter_and_stats(client):
    client.post("/tickets", json={"text": "I forgot my password"})
    client.post("/tickets", json={"text": "Please refund my payment"})
    assert len(client.get("/tickets").json()) == 2
    assert len(client.get("/tickets?category=billing").json()) == 1
    assert client.get("/stats").json() == {"account": 1, "billing": 1}


def test_unclear_text_is_flagged(client):
    res = client.post("/tickets", json={"text": "zzz qqq blorp"})
    assert res.json()["needs_review"] is True

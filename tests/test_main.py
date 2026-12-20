from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_index_renders_german_page() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert '<html lang="de">' in response.text


def test_healthz() -> None:
    assert client.get("/healthz").json() == {"status": "ok"}

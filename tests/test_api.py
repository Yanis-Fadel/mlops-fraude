import pandas as pd
from fastapi.testclient import TestClient

from fraudops import api
from fraudops.config import FEATURES


class FakeModel:
    def predict(self, X):
        s = (X["Amount"] > 1000).astype(float) * 0.9 + 0.05
        return pd.DataFrame({"score": s, "fraud": (s > 0.5).astype(int)})


def test_predict_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG", tmp_path / "pred.csv")
    monkeypatch.setattr(api, "startup", lambda: None)
    api.state.update(model=FakeModel(), version="7", loaded_at="now")
    client = TestClient(api.app)
    tx = {f: 0.0 for f in FEATURES}
    r = client.post("/predict", json={"transactions": [{**tx, "Amount": 5000}, {**tx, "Amount": 20}]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "7" and [p["fraud"] for p in body["predictions"]] == [1, 0]
    assert (tmp_path / "pred.csv").read_text(encoding="utf-8").count("\n") == 3      # en-tête + 2 lignes
    assert client.post("/predict", json={"transactions": [{"V1": 1}]}).status_code == 422
    assert client.post("/predict", json={"transactions": [{**tx, "Amount": -3}]}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"

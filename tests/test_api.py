import io

import numpy as np
import pytest
from PIL import Image

from fl_disease.api import create_app
from fl_disease.config import Config
from fl_disease.model import build_model

SIZE = (64, 64)


@pytest.fixture()
def client(tmp_path):
    cfg = Config(image_size=SIZE, architecture="cnn", model_path=tmp_path / "model.keras",
                 min_clients_per_round=2)
    model = build_model("cnn", input_shape=(*SIZE, 3))
    app = create_app(cfg, model=model)
    app.testing = True
    return app.test_client()


def png_bytes(mode="L"):
    buf = io.BytesIO()
    Image.new(mode, (100, 80), color=128).save(buf, format="PNG")
    buf.seek(0)
    return buf


def npz_bytes(weights):
    buf = io.BytesIO()
    np.savez(buf, **{f"w_{i}": w for i, w in enumerate(weights)})
    buf.seek(0)
    return buf


def get_weights(client):
    resp = client.get("/federated/weights")
    assert resp.status_code == 200
    with np.load(io.BytesIO(resp.data)) as data:
        return [data[k] for k in sorted(data.files, key=lambda k: int(k.split("_")[-1]))]


def test_health(client):
    assert client.get("/health").get_json()["status"] == "ok"


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_predict_accepts_grayscale_and_colour(client, mode):
    resp = client.post("/predict", data={"file": (png_bytes(mode), "xray.png")})
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["result"] in {"Pneumonia Detected", "No Pneumonia Detected"}
    assert 0 <= body["confidence"] <= 100


def test_predict_rejects_bad_input(client):
    assert client.post("/predict").status_code == 400
    resp = client.post("/predict", data={"file": (io.BytesIO(b"x"), "notes.txt")})
    assert resp.status_code == 400
    resp = client.post("/predict", data={"file": (io.BytesIO(b"not an image"), "x.png")})
    assert resp.status_code == 400


def test_federated_round_averages_client_updates(client, tmp_path):
    base = get_weights(client)
    zeros = [np.zeros_like(w) for w in base]
    twos = [np.full_like(w, 2.0) for w in base]

    r1 = client.post("/federated/update", data={"weights": (npz_bytes(zeros), "u.npz"),
                                                "num_samples": "30", "client_id": "a"})
    assert r1.status_code == 202
    # One update is below min_clients_per_round=2
    assert client.post("/federated/aggregate").status_code == 409

    r2 = client.post("/update_weights", json={"weights": [w.tolist() for w in twos],
                                              "num_samples": 10, "client_id": "b"})
    assert r2.status_code == 202

    resp = client.post("/federated/aggregate")
    assert resp.status_code == 200
    assert resp.get_json() == {"message": "Global model updated", "round": 1, "clients": 2, "samples": 40}

    for w in get_weights(client):
        np.testing.assert_allclose(w, 0.5)  # (0*30 + 2*10) / 40
    assert (tmp_path / "model.keras").exists()


def test_update_with_wrong_shapes_is_rejected(client):
    resp = client.post("/federated/update", data={"weights": (npz_bytes([np.zeros(3)]), "u.npz"),
                                                  "num_samples": "5"})
    assert resp.status_code == 400


def test_legacy_demo_payload_is_rejected_with_explanation(client):
    resp = client.post("/update_weights", json={"weights_path": {"layer1": [0.1, 0.2]}})
    assert resp.status_code == 400
    assert "num_samples" in resp.get_json()["error"]

"""Flask API: prediction plus a minimal federated-learning server.

Endpoints
---------
GET  /health                 server status, current round, pending updates
POST /predict                multipart ``file`` (X-ray image) -> result + confidence
GET  /federated/weights      current global weights as a .npz file
POST /federated/update       multipart ``weights`` (.npz) + ``num_samples`` [+ ``client_id``]
POST /federated/aggregate    FedAvg over pending updates -> new global model
POST /update_weights         JSON {"weights": [...], "num_samples": n} (kept for the mobile app)
"""
from __future__ import annotations

import io
import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file

from .config import Config
from .data import allowed_file, preprocess_image
from .federated import ClientUpdate, check_compatible, fedavg

MAX_UPLOAD_MB = 200


class FederatedServer:
    """Holds the global model and the client updates received in the current round."""

    def __init__(self, model, model_path: Path | None, min_clients: int):
        self.model = model
        self.model_path = model_path
        self.min_clients = min_clients
        self.round = 0
        self.pending: list[ClientUpdate] = []
        self.lock = threading.Lock()

    def submit(self, update: ClientUpdate) -> int:
        check_compatible(self.model.get_weights(), update.weights)
        if update.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        with self.lock:
            self.pending.append(update)
            return len(self.pending)

    def aggregate(self, force: bool = False) -> dict:
        with self.lock:
            if not self.pending:
                raise ValueError("no pending client updates")
            if len(self.pending) < self.min_clients and not force:
                raise ValueError(f"need {self.min_clients} client updates, have {len(self.pending)}")
            self.model.set_weights(fedavg(self.pending))
            n_clients, n_samples = len(self.pending), sum(u.num_samples for u in self.pending)
            self.pending = []
            self.round += 1
            if self.model_path:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(self.model_path)
            return {"round": self.round, "clients": n_clients, "samples": n_samples}


def _weights_from_npz(stream) -> list[np.ndarray]:
    with np.load(stream, allow_pickle=False) as data:
        return [data[k] for k in sorted(data.files, key=lambda k: int(k.split("_")[-1]))]


def create_app(config: Config | None = None, model=None) -> Flask:
    cfg = config or Config()
    if model is None:
        from .model import load_or_build
        model = load_or_build(cfg.model_path, architecture=cfg.architecture,
                              input_shape=cfg.input_shape, pretrained=cfg.pretrained,
                              learning_rate=cfg.learning_rate)
    server = FederatedServer(model, cfg.model_path, cfg.min_clients_per_round)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    app.extensions["fl_server"] = server

    @app.get("/health")
    def health():
        return jsonify(status="ok", round=server.round, pending_updates=len(server.pending),
                       min_clients=server.min_clients)

    @app.post("/predict")
    def predict():
        file = request.files.get("file")
        if file is None or file.filename == "":
            return jsonify(error="No file uploaded (expected form field 'file')"), 400
        if not allowed_file(file.filename):
            return jsonify(error="Unsupported file format"), 400
        try:
            image = preprocess_image(file.stream, cfg.image_size)
        except Exception as exc:  # PIL raises several exception types
            return jsonify(error=f"Invalid image: {exc}"), 400
        probability = float(server.model.predict(image, verbose=0)[0][0])
        return jsonify(
            result="Pneumonia Detected" if probability > 0.5 else "No Pneumonia Detected",
            confidence=round(probability * 100, 2),
            round=server.round,
        )

    @app.get("/federated/weights")
    def get_weights():
        buf = io.BytesIO()
        np.savez(buf, **{f"w_{i}": w for i, w in enumerate(server.model.get_weights())})
        buf.seek(0)
        return send_file(buf, mimetype="application/octet-stream", as_attachment=True,
                         download_name=f"global_weights_round{server.round}.npz")

    def _queue(update: ClientUpdate):
        try:
            count = server.submit(update)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(message="Update received", pending_updates=count, round=server.round), 202

    @app.post("/federated/update")
    def federated_update():
        file = request.files.get("weights")
        if file is None:
            return jsonify(error="Expected a .npz file in form field 'weights'"), 400
        try:
            weights = _weights_from_npz(file.stream)
            num_samples = int(request.form["num_samples"])
        except (KeyError, ValueError, OSError) as exc:
            return jsonify(error=f"Invalid update: {exc}"), 400
        return _queue(ClientUpdate(weights, num_samples, request.form.get("client_id", "anonymous")))

    @app.post("/update_weights")
    def update_weights_json():
        data = request.get_json(silent=True) or {}
        if "weights" not in data or "num_samples" not in data:
            return jsonify(error="Expected JSON with 'weights' (list of arrays) and 'num_samples'"), 400
        try:
            weights = [np.asarray(w, dtype=np.float32) for w in data["weights"]]
            update = ClientUpdate(weights, int(data["num_samples"]), str(data.get("client_id", "anonymous")))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid update: {exc}"), 400
        return _queue(update)

    @app.post("/federated/aggregate")
    def aggregate():
        force = request.args.get("force") == "1"
        try:
            summary = server.aggregate(force=force)
        except ValueError as exc:
            return jsonify(error=str(exc)), 409
        return jsonify(message="Global model updated", **summary)

    return app

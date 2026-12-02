"""Start the prediction + federated-learning API server.

    python app.py            # uses settings from environment variables (see README)
"""
from fl_disease.api import create_app
from fl_disease.config import Config

if __name__ == "__main__":
    cfg = Config()
    create_app(cfg).run(host=cfg.host, port=cfg.port)

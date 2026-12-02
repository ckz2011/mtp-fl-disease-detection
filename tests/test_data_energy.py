import io

from PIL import Image

from fl_disease.data import allowed_file, preprocess_image
from fl_disease.energy import measure


def test_preprocess_shape_and_range():
    buf = io.BytesIO()
    Image.new("L", (300, 200), color=255).save(buf, format="PNG")
    buf.seek(0)
    arr = preprocess_image(buf, (224, 224))
    assert arr.shape == (1, 224, 224, 3)
    assert arr.max() <= 1.0 and arr.min() >= 0.0


def test_allowed_file():
    assert allowed_file("scan.JPG")
    assert not allowed_file("scan")
    assert not allowed_file("scan.pdf")


def test_measure_reports_latency():
    m = measure(lambda: sum(range(1000)), runs=10, warmup=1)
    assert m.runs == 10 and m.latency_ms >= 0
    assert m.source in {"rapl", "codecarbon-estimate", "latency-only"}

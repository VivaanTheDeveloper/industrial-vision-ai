import base64
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest
from conftest import picture
from fastapi.testclient import TestClient
from PIL import Image

from api import main
from vision.history import History


def encode(image, kind="PNG"):
    buffer = BytesIO()
    image.save(buffer, kind)
    return buffer.getvalue()


@pytest.fixture
def api(inspector, small_dataset, tmp_path):
    with TestClient(main.create_app(inspector, History(tmp_path / "log"), small_dataset)) as client:
        yield client


def send(api, content, category="washer", name="part.png"):
    return api.post("/inspect", files={"image": (name, content)}, data={"category": category})


def test_health_and_info(api):
    assert api.get("/health").json() == {"status": "ok"}
    info = api.get("/model/info").json()
    nut, washer = info["categories"]
    assert (nut["name"], nut["suggests_types"]) == ("nut", True)
    assert washer["suggests_types"] is False
    assert washer["bank_megabytes"] == 5.9  # 1000 patches, 1536 numbers, 4 bytes each
    assert washer["final_test"] is None


def test_accept_and_reject(api):
    good = send(api, encode(picture())).json()
    assert (good["decision"], good["boxes"]) == ("accept", [])
    bad = send(api, encode(picture(spot=True), "JPEG"))
    assert bad.status_code == 200
    bad = bad.json()
    assert bad["decision"] == "reject"
    assert bad["anomaly_score"] > bad["threshold"]
    assert len(bad["boxes"]) == 1
    assert bad["suggested_type"] is None
    assert bad["model_version"] == "patchcore-washer-01234567"
    heatmap = Image.open(BytesIO(base64.b64decode(bad["heatmap_png"])))
    assert heatmap.size == (224, 224)


def test_suggests_a_type_only_for_rejected_parts(api):
    assert send(api, encode(picture()), "nut").json()["suggested_type"] is None
    assert send(api, encode(picture(spot=True)), "nut").json()["suggested_type"] == "scratch"


def test_bad_requests_get_clear_errors(api, monkeypatch):
    good = encode(picture(spot=True))
    unknown = send(api, good, "banana")
    assert unknown.status_code == 404
    assert "nut, washer" in unknown.json()["detail"]
    assert send(api, b"no picture").status_code == 415
    assert send(api, encode(picture(), "GIF")).status_code == 415
    assert send(api, good[: len(good) // 2]).status_code == 400
    assert api.post("/inspect", data={"category": "washer"}).status_code == 422
    monkeypatch.setattr(main, "MAX_PIXELS", 1000)
    assert send(api, good).status_code == 413
    monkeypatch.setattr(main, "MAX_BYTES", 100)
    assert send(api, good).status_code == 413
    assert api.get("/history").json() == []  # nothing of this was an inspection


def test_load_prepares_without_recording(api):
    assert api.post("/model/washer/load").status_code == 204
    assert api.post("/model/banana/load").status_code == 404
    assert api.get("/history").json() == []


def test_history(api):
    send(api, encode(picture()), name="first.png")
    send(api, encode(picture(spot=True)), "nut", "'; DROP TABLE inspections; --")
    newest, oldest = api.get("/history").json()
    assert newest["name"] == "'; DROP TABLE inspections; --"
    assert (newest["rejected"], oldest["rejected"]) == (True, False)
    assert newest["suggested_type"] == "scratch"
    written = datetime.fromisoformat(newest["time"])
    assert written.utcoffset() == timedelta(0)
    assert abs(datetime.now(UTC) - written) < timedelta(minutes=1)

    assert [row["name"] for row in api.get("/history?category=washer").json()] == ["first.png"]
    assert len(api.get("/history?limit=1").json()) == 1
    assert api.get("/history?limit=0").status_code == 422
    small = api.get(f"/history/{newest['id']}/thumbnail")
    assert Image.open(BytesIO(small.content)).size == (112, 112)
    assert api.get("/history/99/thumbnail").status_code == 404


def test_samples_are_held_out_images_only(api):
    samples = api.get("/samples/washer").json()
    assert len(samples) == 18
    assert not {"0.png", "8.png"} & {sample["name"] for sample in samples}
    first = api.get("/samples/washer/0")
    assert Image.open(BytesIO(first.content)).size == (256, 256)
    for number in ("18", "-1"):
        assert api.get(f"/samples/washer/{number}").status_code == 404
    assert api.get("/samples/washer/..%2Fsplits.csv").status_code in (404, 422)
    assert api.get("/samples/nut").json() == []


def test_works_without_the_dataset(inspector, small_dataset, tmp_path):
    data = small_dataset.data.model_copy(update={"root": tmp_path / "nothing"})
    config = small_dataset.model_copy(update={"data": data})
    with TestClient(main.create_app(inspector, History(tmp_path / "log"), config)) as api:
        assert api.get("/samples/washer").json() == []

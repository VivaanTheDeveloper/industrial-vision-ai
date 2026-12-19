"""Runs the real dashboard code against the real API code, with a fake model."""

from pathlib import Path

import httpx
import pytest
from conftest import picture
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import as_png, create_app
from dashboard import app, client, visuals
from vision.history import History

APP = str(Path(app.__file__))


@pytest.fixture
def api(inspector, small_dataset, tmp_path, monkeypatch):
    service = create_app(inspector, History(tmp_path / "log"), small_dataset)
    with TestClient(service):  # loads the models once
        monkeypatch.setattr(client, "connect", lambda: TestClient(service))
        yield


def open_page(function):
    """Run one page function like Streamlit does."""
    script = (
        "from dashboard import app, client\n"
        f"app.{function}({'client.model_info()' if function not in FROM_FILES else ''})"
    )
    page = AppTest.from_string(script, default_timeout=30).run()
    assert not page.exception
    return page


FROM_FILES = ("report_page", "about_page")


def metrics(page):
    return {metric.label: metric.value for metric in page.metric}


def test_inspect_a_sample(api):
    page = open_page("inspect_page")
    page.selectbox[0].select("washer").run()
    page.number_input[0].set_value(17)  # the last ones have a dent
    page.button[0].click().run()
    assert not page.exception
    assert metrics(page)["True label"] == "dent"
    page.slider[0].set_value(0.8).run()
    assert metrics(page)["True label"] == "dent"
    assert len(client.history(10, None)) == 1  # the slider did not inspect again


def test_conveyor_counts_every_part(api):
    page = open_page("conveyor_page")
    page.selectbox[0].select("washer").run()
    page.slider[1].set_value(5)
    page.slider[2].set_value(40)
    rate = page.slider[0]
    assert rate.label == "Parts per second"
    rate.set_value(5.0)
    page.button[0].click().run()
    assert not page.exception
    values = metrics(page)
    inspected = int(values["Accepted"]) + int(values["Rejected"])
    assert inspected + int(values["Missed, too fast"]) == 5
    assert len(client.history(10, None)) == inspected  # preparing is not recorded


def test_history_page(api):
    assert "No inspections yet" in open_page("history_page").info[0].value
    parts = [entry["id"] for entry in client.samples("washer")][5:9]
    for number in parts:
        client.inspect(client.sample("washer", number), f"{number}.png", "washer")
    page = open_page("history_page")
    assert metrics(page)["Inspected"] == "4"
    assert metrics(page)["Rejected"] == "2 of 4 (50.0%)"
    assert len(page.dataframe[0].value) == 4


def test_report_and_about_show_result_files():
    report = open_page("report_page")
    total = app.load_result("final_test.json")["patchcore_total"]
    shown = metrics(report)["Defects caught"]
    assert shown.startswith(f"{total['defects_caught']} of {total['defects']} ")
    assert len(report.dataframe[0].value) == 15
    assert "non-commercial" in open_page("about_page").markdown[0].value


def test_whole_app_explains_a_missing_api(monkeypatch):
    nobody = httpx.Client(base_url="http://127.0.0.1:9")
    monkeypatch.setattr(client, "connect", lambda: nobody)
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    assert "No answer from the API" in page.error[0].value


def test_errors_of_the_api_reach_the_user(api):
    with pytest.raises(client.ApiError, match="Not a picture"):
        client.inspect(b"nonsense", "x.png", "washer")


def test_parts_are_mixed():
    available = [{"defect_type": "good"}] * 30 + [{"defect_type": "dent"}] * 30
    kinds = [part["defect_type"] for part in app.choose_parts(available, 0.2, 20)]
    assert (kinds.count("good"), kinds.count("dent")) == (16, 4)


def test_a_rejected_part_without_box_is_still_marked(inspector):
    photo = as_png(inspector.inspect(picture(), "washer").photo)
    result = {"photo_png": photo, "boxes": [], "peak": (50, 60), "decision": "reject"}
    plain = visuals.marked_photo(result | {"decision": "accept"})
    assert visuals.marked_photo(result) != plain

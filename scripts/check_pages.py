"""Open every dashboard page inside its container, with the real API behind it.

``docker compose exec -T dashboard python - < scripts/check_pages.py``

A web server can answer "ok" although every page fails, for example because a package is missing.
"""

from streamlit.testing.v1 import AppTest

PAGES = {
    "inspect_page": "client.model_info()",
    "conveyor_page": "client.model_info()",
    "history_page": "client.model_info()",
    "report_page": "",
    "about_page": "",
}

for name, argument in PAGES.items():
    script = f"from dashboard import app, client\napp.{name}({argument})"
    page = AppTest.from_string(script, default_timeout=60).run()
    assert not page.exception, (name, page.exception)
    assert not page.error, (name, page.error)
    if name == "inspect_page":
        page.button[0].click().run()
        assert not page.exception, page.exception
        assert "Time in the model" in [metric.label for metric in page.metric]
    if name == "history_page":
        assert len(page.dataframe) == 1, "The history is empty"
    print(name, "works")

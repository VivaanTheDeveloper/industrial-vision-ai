"""Check the running demo from outside, like a user would.

Start it first, see ``docker-compose.demo.yml``. The normal tests replace the model with a fake one.
This one uses the finished images with a real model, so it finds forgotten files and packages.
"""

import os
from collections import Counter

import httpx

API = f"http://127.0.0.1:{os.environ.get('API_PORT', 8000)}"
DASHBOARD = f"http://127.0.0.1:{os.environ.get('DASHBOARD_PORT', 8501)}"


def main() -> None:
    """Inspect all samples and check the answers."""
    with httpx.Client(base_url=API, timeout=60) as api:
        assert api.get("/health").json() == {"status": "ok"}
        assert [entry["name"] for entry in api.get("/model/info").json()["categories"]] == [
            "washer"
        ], "The demo model is not running. Use docker-compose.demo.yml"
        before = len(api.get("/history", params={"limit": 5000}).json())

        inspected, rejected = Counter(), Counter()
        for sample in api.get("/samples/washer").json():
            picture = api.get(f"/samples/washer/{sample['id']}").content
            answer = api.post(
                "/inspect",
                files={"image": (sample["name"], picture)},
                data={"category": "washer"},
            )
            answer.raise_for_status()
            inspected[sample["defect_type"]] += 1
            rejected[sample["defect_type"]] += answer.json()["decision"] == "reject"
        print({kind: f"{rejected[kind]} of {count} rejected" for kind, count in inspected.items()})
        # Not stricter, because this checks the installation and not the quality of the model.
        assert rejected["good"] <= 4
        assert rejected["missing_hole"] == inspected["missing_hole"] > 0

        history = api.get("/history", params={"limit": 5000}).json()
        assert len(history) == before + inspected.total()
        assert api.get(f"/history/{history[0]['id']}/thumbnail").status_code == 200
        wrong = api.post("/inspect", files={"image": ("x", b"x")}, data={"category": "washer"})
        assert wrong.status_code == 415
    assert httpx.get(f"{DASHBOARD}/_stcore/health", timeout=30).text == "ok"
    print("The demo works")


if __name__ == "__main__":
    main()

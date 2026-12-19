"""The inspection dashboard. Start the API first, then ``make dashboard``.

Inspections and history come from the API. The model report reads the files in ``results/``, so it
cannot show a number that the code did not produce.
"""

import json
import os
import random
import time
from collections import deque
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import client, visuals
from dashboard.client import ApiError
from vision.pace import arrivals

RESULTS = Path(os.environ.get("RESULTS", Path(__file__).parents[1] / "results"))
TIME_ZONE = "Asia/Kolkata"  # the API stores UTC, and containers run in UTC too
MODEL_NAMES = {
    "patchcore": "PatchCore",
    "finetuned": "Fine-tuned ResNet-18",
    "logistic": "Logistic regression",
}


def load_result(name: str) -> dict:
    """Read a file from ``results/``."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def share(part: int, whole: int) -> str:
    """Write a share with its counts, because a percentage alone hides how few images there are."""
    return f"{part} of {whole} ({part / whole:.1%})" if whole else "-"


def choose_category(info: dict) -> dict:
    """Let the user pick a category, and show its final test result."""
    by_name = {category["name"]: category for category in info["categories"]}
    names = list(by_name)
    start = names.index("cable") if "cable" in names else 0
    category = by_name[st.selectbox("Product", names, index=start)]
    test = category["final_test"]
    if test:
        st.caption(
            f"Final test for this product: {test['defects_caught']} of {test['defects']} defects "
            f"caught, {test['good_parts_rejected']} of {test['good_parts']} good parts rejected."
        )
    return category


def show_result(result: dict, opacity: float) -> None:
    """Show decision, pictures and numbers of one inspection."""
    st.html(visuals.banner(result))
    left, right = st.columns(2)
    left.image(visuals.marked_photo(result), caption="What the model saw", width="stretch")
    right.image(
        visuals.heatmap(result, opacity),
        caption="Blue is normal, red is suspicious",
        width="stretch",
    )


def inspect_page(info: dict) -> None:
    """Inspect a single picture."""
    st.title("Inspect a part")
    controls, output = st.columns([1, 2.4], gap="large")
    with controls:
        category = choose_category(info)
        available = client.samples(category["name"])
        sources = ["Held-out sample", "Upload"] if available else ["Upload"]
        if st.radio("Picture from", sources, horizontal=True) == "Upload":
            file = st.file_uploader("Picture of one part", type=["png", "jpg", "jpeg", "bmp"])
            chosen = (file.getvalue(), file.name, None) if file else None
            st.caption("The model only knows this product, photographed as in MVTec AD.")
        else:
            number = st.number_input(f"Sample, 0 to {len(available) - 1}", 0, len(available) - 1)
            entry = available[number]
            chosen = (None, entry["name"], entry["defect_type"])
        if st.button("Inspect", type="primary", disabled=chosen is None, width="stretch"):
            content, name, truth = chosen
            content = content or client.sample(category["name"], number)
            result = client.inspect(content, name, category["name"])
            # Kept, so that moving the slider does not inspect the part again.
            st.session_state["result"] = (result, truth)
        opacity = st.slider("Heatmap strength", 0.0, 1.0, 0.5)

    with output:
        if "result" not in st.session_state:
            st.info("Choose a picture and press Inspect.")
            return
        result, truth = st.session_state["result"]
        show_result(result, opacity)
        values = st.columns(3)
        values[0].metric("Product", result["category"])
        values[1].metric("Time in the model", f"{result['latency_ms']:.0f} ms")
        values[2].metric("True label", truth or "unknown")
        if result["suggested_type"]:
            st.warning(
                f"**Suggested type: {result['suggested_type']}.** A guess by a second model. It "
                "only knows the types it was trained on, so for a new kind of defect it is wrong."
            )
        elif result["decision"] == "reject":
            st.caption("The model says that something deviates, and where. It cannot name it.")


def choose_parts(available: list[dict], defect_share: float, count: int) -> list[dict]:
    """Mix good and defective samples in random order. Always the same one, so runs compare."""
    good = [entry for entry in available if entry["defect_type"] == "good"]
    defects = [entry for entry in available if entry["defect_type"] != "good"]
    chance = random.Random(0)
    wanted = min(round(count * defect_share), len(defects))
    parts = chance.sample(defects, wanted) + chance.sample(good, min(count - wanted, len(good)))
    chance.shuffle(parts)
    return parts


def conveyor_page(info: dict) -> None:
    """Send pictures to the API at a fixed pace."""
    st.title("Conveyor simulation")
    controls, output = st.columns([1, 2.4], gap="large")
    with controls:
        category = choose_category(info)["name"]
        available = client.samples(category)
        files = st.file_uploader(
            "Own pictures instead of samples",
            type=["png", "jpg", "jpeg", "bmp"],
            accept_multiple_files=True,
        )
        rate = st.slider("Parts per second", 0.5, 10.0, 2.0, 0.5)
        count = st.slider("Number of parts", 5, 50, 20)
        defect_share = st.slider("Defective parts (%)", 0, 100, 20) / 100
        started = st.button("Start", type="primary", width="stretch")
        st.button("Stop", width="stretch", help="Any click ends the run")

    if files:
        parts = [{"name": file.name, "content": file.getvalue()} for file in files]
    else:
        parts = choose_parts(available, defect_share, count)
    with output:
        if not parts:
            st.info("The dataset is not on this computer. Upload some pictures.")
        elif not started:
            st.info("Press Start. Parts do not wait: if they come too fast, some are missed.")
        else:
            run_conveyor(parts, category, rate)


def run_conveyor(parts: list[dict], category: str, rate: float) -> None:
    """Inspect parts as they arrive, and show the latest one with running totals."""
    for part in parts:  # load first, so that reading files does not slow down the belt
        part.setdefault("content", None)
        if part["content"] is None:
            part["content"] = client.sample(category, part["id"])
    client.load(category)
    numbers, latest, feed = st.empty(), st.empty(), st.empty()
    accepted = rejected = missed = 0
    recent = deque(maxlen=8)
    began = time.perf_counter()
    for index, skipped in arrivals(len(parts), rate):
        result = client.inspect(parts[index]["content"], parts[index]["name"], category)
        missed += skipped
        bad = result["decision"] == "reject"
        rejected += bad
        accepted += not bad
        speed = (accepted + rejected) / (time.perf_counter() - began)
        with numbers.container():
            totals = st.columns(4)
            totals[0].metric("Accepted", accepted)
            totals[1].metric("Rejected", rejected)
            totals[2].metric("Missed, too fast", missed)
            totals[3].metric("Inspected per second", f"{speed:.1f}")
        with latest.container():
            show_result(result, 0.5)
        recent.appendleft((visuals.marked_photo(result).resize((128, 128)), bad))
        with feed.container():
            for column, (small, was_bad) in zip(st.columns(8), recent, strict=False):
                column.image(small, caption="✕ reject" if was_bad else "✓ accept")
    st.success(f"Done: {accepted} accepted, {rejected} rejected, {missed} missed.")


def history_page(info: dict) -> None:
    """Show past inspections."""
    st.title("Inspection history")
    names = [category["name"] for category in info["categories"]]
    left, right, _ = st.columns([1, 1, 2])
    category = left.selectbox("Product", ["All", *names])
    limit = right.selectbox("Show the latest", [100, 500, 5000], index=1)
    rows = client.history(limit, None if category == "All" else category)
    if not rows:
        st.info("No inspections yet.")
        return
    history = pd.DataFrame(rows)
    history["local_time"] = pd.to_datetime(history["time"], format="ISO8601").dt.tz_convert(
        TIME_ZONE
    )

    rejected = int(history["rejected"].sum())
    values = st.columns([1, 1.6, 1, 1])
    values[0].metric("Inspected", len(history))
    values[1].metric("Rejected", share(rejected, len(history)))
    values[2].metric("Typical time (p50)", f"{history['latency_ms'].quantile(0.5):.0f} ms")
    values[3].metric("Slow cases (p95)", f"{history['latency_ms'].quantile(0.95):.0f} ms")

    oldest_first = history.iloc[::-1]
    st.subheader("Share of rejected parts")
    st.plotly_chart(visuals.reject_rate(oldest_first), width="stretch")
    left, right = st.columns(2)
    left.subheader("Scores")
    left.plotly_chart(visuals.score_distribution(history), width="stretch")
    right.subheader("Time per part")
    right.plotly_chart(visuals.latency(oldest_first), width="stretch")

    st.subheader("Latest parts")
    for column, row in zip(st.columns(8), rows[:8], strict=False):
        caption = "✕ reject" if row["rejected"] else "✓ accept"
        column.image(client.thumbnail(row["id"]), caption=caption, width="stretch")
    table = pd.DataFrame(
        {
            "Time (India)": history["local_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Product": history["category"],
            "Decision": history["rejected"].map({True: "✕ reject", False: "✓ accept"}),
            "Score": history["score"].round(2),
            "Limit": history["threshold"].round(2),
            "Suggested type": history["suggested_type"].fillna(""),
            "Time (ms)": history["latency_ms"].round().astype(int),
            "File": history["name"],
        }
    )
    st.dataframe(table, hide_index=True, width="stretch")


def report_page() -> None:
    """Show the measured results. Every number comes from ``results/``."""
    st.title("Model report")
    final, benchmark = load_result("final_test.json"), load_result("benchmark.json")
    total = final["patchcore_total"]
    values = st.columns(3)
    values[0].metric("Defects caught", share(total["defects_caught"], total["defects"]))
    values[1].metric(
        "Good parts rejected", share(total["good_parts_rejected"], total["good_parts"])
    )
    speed = load_result("speed.json")
    values[2].metric("Speed on CPU", f"{speed['runtimes']['ONNX Runtime, CPU']['fps']} per second")
    st.caption("Held-out images of all products, used once. Thresholds were fixed before.")

    test, standard, unseen, fast = st.tabs(
        ["Final test", "Benchmark", "Unseen defect types", "Speed"]
    )
    with test:
        rows = [
            {
                "Product": name,
                "Defects caught": share(row["defects_caught"], row["defects"]),
                "Good parts rejected": share(row["good_parts_rejected"], row["good_parts"]),
            }
            for name, row in final["patchcore"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")
    with standard:
        st.write("Official MVTec AD test set. These metrics need no threshold.")
        columns = {
            "baseline_image_auroc": "Baseline, image AUROC",
            "patchcore_image_auroc": "PatchCore, image AUROC",
            "patchcore_pixel_auroc": "PatchCore, pixel AUROC",
            "patchcore_aupro": "PatchCore, AUPRO",
        }
        table = pd.DataFrame(benchmark["categories"]).T[list(columns)].astype(float) * 100
        table.loc["Average"] = table.mean()
        table = table.rename(columns=columns).rename_axis("Product").reset_index()
        numbers = {name: st.column_config.NumberColumn(format="%.2f") for name in columns.values()}
        st.dataframe(
            table, hide_index=True, width="stretch", height="content", column_config=numbers
        )
    with unseen:
        st.write(
            "One defect type at a time was left out of the training. How many defects of exactly "
            "this type are still caught? Average over 15 types in three products."
        )
        rows = [
            {
                "Model": name,
                "Type known": final["average_unseen"][key]["caught_when_seen"] * 100,
                "Type never seen": final["average_unseen"][key]["caught_when_unseen"] * 100,
            }
            for key, name in MODEL_NAMES.items()
        ]
        st.plotly_chart(visuals.unseen_types(pd.DataFrame(rows)), width="stretch")
        st.write(
            "PatchCore learns from good parts only, so for it every defect is new. This is a "
            "protocol of our own, not comparable with published numbers."
        )
        st.subheader("All models on the same images")
        rows = [
            {
                "Product": category,
                "Model": name,
                "Defects caught": share(row["defects_caught"], row["defects"]),
                "Good parts rejected": share(row["good_parts_rejected"], row["good_parts"]),
            }
            for category, result in final["comparison"].items()
            for key, name in MODEL_NAMES.items()
            for row in [result["types_known"][key]]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")
    with fast:
        machine = speed["hardware"]
        st.write(
            f"One image at a time. {machine['cpu']}, {machine['gpu']}. Memory bank with "
            f"{speed['bank_patches']} patches."
        )
        steps = pd.DataFrame({n: row["steps_p50_ms"] for n, row in speed["runtimes"].items()}).T
        steps.columns = [name.capitalize() for name in steps.columns]
        st.plotly_chart(visuals.time_per_step(steps), width="stretch")
        table = pd.DataFrame(speed["runtimes"]).T[["p50_ms", "p95_ms", "fps"]]
        table.columns = ["Typical (p50, ms)", "Slow cases (p95, ms)", "Images per second"]
        st.dataframe(table, width="stretch")


def about_page() -> None:
    """Say what the system can and cannot do."""
    naming = load_result("final_test.json")["comparison"]["metal_nut"]["type_naming"]
    st.title("About")
    st.markdown(
        f"""
**How it works.** PatchCore has only seen good parts. It stores what small patches of them look
like. In a new picture, each patch is compared with the most similar stored one. A large distance
means: this does not look like a good part.

**What it can do**
- Say whether a part deviates from good ones, and where
- Find kinds of defects that nobody has seen before

**What it cannot do**
- **Name the defect.** Only for `metal_nut`, a second model suggests a type. In the final test it
  was right for {naming["correct"]} of {naming["images"]} defects
- **Judge other products.** Every product needs its own good pictures, taken in the same way
- **Replace a test on site.** The pictures come from one dataset, taken in a laboratory. Some
  products work poorly, see the model report

**Licence.** The models were trained on
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (CC BY-NC-SA 4.0). They are for
non-commercial, research and portfolio use only.
"""
    )


def main() -> None:
    """Show the menu and the chosen page."""
    st.set_page_config(page_title="Visual inspection", page_icon="🔎", layout="wide")

    def with_api(page: object, title: str, path: str, icon: str) -> st.Page:
        def show() -> None:
            try:
                page(client.model_info())
            except ApiError as error:
                st.error(str(error))

        return st.Page(show, title=title, url_path=path, icon=icon)

    st.navigation(
        [
            with_api(inspect_page, "Inspect", "inspect", ":material/search:"),
            with_api(conveyor_page, "Conveyor", "conveyor", ":material/conveyor_belt:"),
            with_api(history_page, "History", "history", ":material/history:"),
            st.Page(report_page, title="Model report", url_path="report", icon=":material/table:"),
            st.Page(about_page, title="About", url_path="about", icon=":material/info:"),
        ]
    ).run()


if __name__ == "__main__":
    main()

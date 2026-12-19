"""The inspection service. Start it with ``make serve``, then open http://localhost:8000/docs.

This file only deals with requests and answers. The inspection itself is in ``vision.inference``.
"""

import base64
import json
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from api.schemas import (
    BoxOut,
    CategoryInfo,
    FinalTest,
    Health,
    HistoryEntry,
    InspectionOut,
    ModelInfo,
    Sample,
)
from vision.config import PROJECT_ROOT, Config, load_config
from vision.history import History
from vision.inference import Inspector

MAX_BYTES = 10 * 1024**2
MAX_PIXELS = 40_000_000  # a small file can unpack into a huge picture and fill the memory
FORMATS = ("PNG", "JPEG", "BMP")
HISTORY_FOLDER = Path(os.environ.get("VISION_HISTORY", PROJECT_ROOT / "data" / "history"))
FINAL_TEST = PROJECT_ROOT / "results" / "final_test.json"


def read_upload(content: bytes) -> Image.Image:
    """Open an uploaded picture, or answer with a clear error."""
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_BYTES // 1024**2} MB")
    try:
        image = Image.open(BytesIO(content), formats=FORMATS)
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(415, f"Not a picture in one of these formats: {FORMATS}") from None
    if image.width * image.height > MAX_PIXELS:
        raise HTTPException(413, f"The picture has more than {MAX_PIXELS // 10**6} million pixels")
    try:
        return image.convert("RGB")  # only now the whole file is decoded
    except (OSError, SyntaxError, ValueError):
        raise HTTPException(400, "The picture is damaged") from None


def as_png(picture: np.ndarray) -> str:
    """Return an RGB picture as base64 text, which fits into JSON."""
    buffer = BytesIO()
    Image.fromarray(picture).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def held_out(config: Config, category: str) -> pd.DataFrame:
    """Return the held-out images of a category. Empty if the dataset is not on this computer."""
    if not config.data.splits.is_file() or not config.data.root.is_dir():
        return pd.DataFrame(columns=["path", "defect_type"])
    splits = pd.read_csv(config.data.splits, keep_default_na=False)
    chosen = (splits["category"] == category) & (splits["part"] == "held_out")
    return splits[chosen].reset_index(drop=True)


def create_app(
    inspector: Inspector | None = None, history: History | None = None, config: Config | None = None
) -> FastAPI:
    """Build the service. Tests pass their own small inspector and history."""
    config = config or load_config()
    parts: dict = {"inspector": inspector, "history": history}
    # One inspection at a time. The memory bank is shared, and the model uses all CPU cores anyway.
    lock = threading.Lock()

    @asynccontextmanager
    async def prepare(_: FastAPI) -> AsyncIterator[None]:
        """Load the models once, before the first request."""
        parts["inspector"] = parts["inspector"] or Inspector(config)
        parts["history"] = parts["history"] or History(HISTORY_FOLDER)
        yield

    app = FastAPI(
        title="Visual inspection",
        description="Finds parts that deviate from good ones. Trained on MVTec AD, so for "
        "non-commercial, research and portfolio use only.",
        lifespan=prepare,
    )

    def check(category: str) -> None:
        if category not in parts["inspector"].categories:
            known = ", ".join(parts["inspector"].categories)
            raise HTTPException(404, f"Unknown category {category!r}. Known: {known}")

    @app.get("/health")
    def health() -> Health:
        """Tell whether the service is ready. It only answers once the models are loaded."""
        return Health()

    @app.get("/model/info")
    def model_info() -> ModelInfo:
        """Describe the models, with their results from the final test."""
        inspector = parts["inspector"]
        tested = {}
        if FINAL_TEST.is_file():
            tested = json.loads(FINAL_TEST.read_text(encoding="utf-8"))["patchcore"]
        categories = []
        for name in inspector.categories:
            patches, length = inspector.bank_shape(name)
            categories.append(
                CategoryInfo(
                    name=name,
                    threshold=inspector.thresholds[name]["image_threshold"],
                    bank_patches=patches,
                    bank_megabytes=round(patches * length * 4 / 1024**2, 1),
                    suggests_types=name in inspector.type_names,
                    model_version=inspector.version(name),
                    final_test=FinalTest(**tested[name]) if name in tested else None,
                )
            )
        return ModelInfo(
            backbone=config.patchcore.backbone, image_size=config.image.crop, categories=categories
        )

    @app.post("/model/{category}/load", status_code=204)
    def load(category: str) -> None:
        """Load the memory bank of a category, so that the next inspection is not slow."""
        check(category)
        with lock:
            parts["inspector"].prepare(category)

    # Normal functions, not "async" ones: FastAPI then runs them in threads, and /health still
    # answers while an inspection is running.
    @app.post("/inspect")
    def inspect(
        image: Annotated[UploadFile, File(description="PNG, JPEG or BMP, up to 10 MB")],
        category: Annotated[str, Form(description="What is in the picture")],
    ) -> InspectionOut:
        """Inspect one picture and save the result in the history."""
        check(category)
        picture = read_upload(image.file.read(MAX_BYTES + 1))
        inspector = parts["inspector"]
        with lock:
            result = inspector.inspect(picture, category)
        version = inspector.version(category)
        number = parts["history"].add(result, image.filename or "unnamed", version)
        return InspectionOut(
            id=number,
            category=category,
            decision="reject" if result.rejected else "accept",
            anomaly_score=result.score,
            threshold=result.threshold,
            suggested_type=result.suggested_type,
            boxes=[BoxOut(**vars(box)) for box in result.boxes],
            peak=result.peak,
            photo_png=as_png(result.photo),
            heatmap_png=as_png(result.heatmap(opacity=1.0)),
            latency_ms=result.latency_ms,
            model_version=version,
        )

    @app.get("/history")
    def read_history(
        limit: Annotated[int, Query(ge=1, le=5000)] = 500, category: str | None = None
    ) -> list[HistoryEntry]:
        """Return past inspections, newest first. Times are in UTC."""
        return [HistoryEntry(**row) for row in parts["history"].read(limit, category)]

    @app.get("/history/{number}/thumbnail")
    def thumbnail(number: int) -> FileResponse:
        """Return the small picture of a past inspection."""
        path = parts["history"].thumbnail(number)
        if path is None:
            raise HTTPException(404, "No such picture")
        return FileResponse(path)

    @app.get("/samples/{category}")
    def samples(category: str) -> list[Sample]:
        """List images to try. Empty if the dataset is not on this computer."""
        check(category)
        rows = held_out(config, category)
        return [
            Sample(id=number, name=row["path"], defect_type=row["defect_type"])
            for number, row in rows.iterrows()
        ]

    @app.get("/samples/{category}/{number}")
    def sample(category: str, number: int) -> FileResponse:
        """Return one image to try.

        It is chosen by number, never by path. Otherwise a request could ask for any file.
        """
        check(category)
        rows = held_out(config, category)
        if not 0 <= number < len(rows):
            raise HTTPException(404, "No such sample")
        return FileResponse(config.data.root / rows.loc[number, "path"])

    return app


app = create_app()

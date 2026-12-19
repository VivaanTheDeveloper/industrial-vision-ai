"""What the API returns. FastAPI checks its answers against these and builds ``/docs`` from them."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Answer(BaseModel):
    # Pydantic reserves names that start with "model_". We need "model_version".
    model_config = ConfigDict(protected_namespaces=())


class Health(_Answer):
    """The service is ready."""

    status: Literal["ok"] = "ok"


class BoxOut(_Answer):
    """A suspicious area, in pixels of ``photo_png``."""

    left: int
    top: int
    width: int
    height: int
    score: float


class InspectionOut(_Answer):
    """The result for one part."""

    id: int = Field(description="Number in the history")
    category: str
    decision: Literal["accept", "reject"]
    anomaly_score: float
    threshold: float = Field(description="Parts with a higher score are rejected")
    suggested_type: str | None = Field(
        description="A guess at the kind of defect. Only for rejected parts of some categories"
    )
    boxes: list[BoxOut]
    peak: tuple[int, int] = Field(description="x and y of the most suspicious spot")
    photo_png: str = Field(description="The area that the model saw, base64")
    heatmap_png: str = Field(description="Anomaly map in colours, base64. Lay it over the photo")
    latency_ms: float
    model_version: str


class FinalTest(_Answer):
    """Result on held-out images, from ``results/final_test.json``."""

    defects: int
    defects_caught: int
    good_parts: int
    good_parts_rejected: int


class CategoryInfo(_Answer):
    """One category that can be inspected."""

    name: str
    threshold: float
    bank_patches: int
    bank_megabytes: float = Field(description="In memory")
    suggests_types: bool
    model_version: str
    final_test: FinalTest | None


class ModelInfo(_Answer):
    """The models behind the service."""

    model: str = "PatchCore"
    backbone: str
    image_size: int
    categories: list[CategoryInfo]


class HistoryEntry(_Answer):
    """One past inspection."""

    id: int
    time: datetime
    category: str
    name: str
    rejected: bool
    score: float
    threshold: float
    suggested_type: str | None
    latency_ms: float
    model_version: str


class Sample(_Answer):
    """A held-out dataset image to try. Only available where the dataset is."""

    id: int
    name: str
    defect_type: str

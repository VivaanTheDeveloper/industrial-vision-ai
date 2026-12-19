"""The record of all inspections, in one SQLite file plus small pictures.

SQLite is a database in a single file. It needs no server, which is enough for one inspection
station. Times are stored in UTC, so they stay correct wherever the program runs. Whoever shows them
converts them to local time.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from vision.inference import Inspection

THUMBNAIL_SIZE = 112
TABLE = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY,
    time TEXT NOT NULL,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    rejected INTEGER NOT NULL,
    score REAL NOT NULL,
    threshold REAL NOT NULL,
    suggested_type TEXT,
    latency_ms REAL NOT NULL,
    model_version TEXT NOT NULL,
    thumbnail TEXT
)
"""


class History:
    """Saves inspections and reads them back."""

    def __init__(self, folder: Path) -> None:
        """Create the folder and the table if they do not exist yet."""
        self.folder = folder
        (folder / "thumbnails").mkdir(parents=True, exist_ok=True)
        with self._connect() as database:
            database.execute(TABLE)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A new connection each time, because the API answers requests in several threads.
        database = sqlite3.connect(self.folder / "inspections.db")
        database.row_factory = sqlite3.Row
        try:
            with database:  # saves at the end, or undoes everything after an error
                yield database
        finally:
            database.close()

    def add(self, inspection: Inspection, name: str, model_version: str) -> int:
        """Save one inspection and return its number."""
        values = {
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "category": inspection.category,
            "name": name,
            "rejected": int(inspection.rejected),
            "score": inspection.score,
            "threshold": inspection.threshold,
            "suggested_type": inspection.suggested_type,
            "latency_ms": inspection.latency_ms,
            "model_version": model_version,
        }
        columns, places = ", ".join(values), ", ".join(f":{name}" for name in values)
        with self._connect() as database:
            # Only fixed column names go into the text. Values always go in separately.
            number = database.execute(
                f"INSERT INTO inspections ({columns}) VALUES ({places})", values
            ).lastrowid
            thumbnail = f"thumbnails/{number}.jpg"
            picture = Image.fromarray(inspection.marked_photo())
            picture.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
            picture.save(self.folder / thumbnail)
            database.execute(
                "UPDATE inspections SET thumbnail = ? WHERE id = ?", (thumbnail, number)
            )
        return number

    def read(self, limit: int, category: str | None = None) -> list[dict]:
        """Return the latest inspections, newest first."""
        with self._connect() as database:
            rows = database.execute(
                "SELECT * FROM inspections WHERE ? IS NULL OR category = ? "
                "ORDER BY id DESC LIMIT ?",
                (category, category, limit),
            ).fetchall()
        return [dict(row) | {"rejected": bool(row["rejected"])} for row in rows]

    def thumbnail(self, number: int) -> Path | None:
        """Return the picture of an inspection, if it exists."""
        path = self.folder / "thumbnails" / f"{number}.jpg"
        return path if path.is_file() else None

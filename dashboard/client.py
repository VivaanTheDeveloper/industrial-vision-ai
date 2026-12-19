"""All calls from the dashboard to the API. The dashboard has no model of its own."""

import os
from functools import cache

import httpx

# Not "localhost": Windows then tries another address first, and every connection takes 2 seconds.
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """The API refused or could not be reached. The message is meant for the user."""


@cache
def connect() -> httpx.Client:
    """Open a connection once and keep it. Tests connect to an API in the same process instead."""
    return httpx.Client(base_url=API_URL, timeout=60)


def _send(method: str, path: str, **details: object) -> httpx.Response:
    try:
        answer = connect().request(method, path, **details)
    except httpx.HTTPError as error:
        raise ApiError(f"No answer from the API at {API_URL} ({type(error).__name__})") from error
    if answer.is_error:
        try:
            reason = answer.json()["detail"]
        except (ValueError, KeyError):
            reason = answer.reason_phrase
        raise ApiError(f"The API refused: {reason}")
    return answer


def model_info() -> dict:
    """Return the models and categories."""
    return _send("GET", "/model/info").json()


def load(category: str) -> None:
    """Let the API load a category before the first part arrives."""
    _send("POST", f"/model/{category}/load")


def inspect(content: bytes, name: str, category: str) -> dict:
    """Inspect one picture."""
    files = {"image": (name, content)}
    return _send("POST", "/inspect", files=files, data={"category": category}).json()


def history(limit: int, category: str | None) -> list[dict]:
    """Return past inspections, newest first."""
    choice = {"limit": limit} | ({"category": category} if category else {})
    return _send("GET", "/history", params=choice).json()


def thumbnail(number: int) -> bytes:
    """Return the small picture of a past inspection."""
    return _send("GET", f"/history/{number}/thumbnail").content


def samples(category: str) -> list[dict]:
    """Return the dataset images that can be tried."""
    return _send("GET", f"/samples/{category}").json()


def sample(category: str, number: int) -> bytes:
    """Return one dataset image."""
    return _send("GET", f"/samples/{category}/{number}").content

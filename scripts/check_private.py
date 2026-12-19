"""Fail if a private file, dataset image or model weight is in git, now or in any past commit.

Why look at history: deleting a file in a later commit does not remove it. Anyone who clones the
repository can still get it. Run this before every push with ``make check-private``.
"""

import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

PRIVATE_NAMES = {"progress.md", ".env"}
PRIVATE_FOLDERS = {"private"}
PUBLIC_ROOT_MARKDOWN = {"readme.md"}  # other notes in the top folder stay on the laptop
PUBLIC_HIDDEN_FOLDERS = {".github", ".streamlit"}  # other hidden folders hold local settings
WEIGHT_SUFFIXES = {
    ".ckpt", ".data", ".db", ".faiss", ".joblib", ".npy", ".npz", ".onnx", ".pt", ".pth",
    ".safetensors", ".sqlite", ".sqlite3",
}  # fmt: skip
IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PUBLIC_IMAGE_FOLDER = "docs/images/"  # only synthetic images and photos of our own object
ALLOWED_IN_IGNORED_FOLDERS = {"data/README.md", "models/model_card.md"}

# These use drawn images only. Any other notebook must be committed without output, because its
# output can contain dataset images.
NOTEBOOKS_WITH_OUTPUT = {"notebooks/00_opencv_basics.ipynb", "notebooks/01_cv_tasks_overview.ipynb"}


def problem_with(path: str) -> str | None:
    """Say why a repository path must not be committed, or return None if it is fine."""
    parts = PurePosixPath(path.lower()).parts
    suffix = PurePosixPath(path.lower()).suffix
    folders = set(parts[:-1])
    if (
        parts[-1] in PRIVATE_NAMES
        or PRIVATE_FOLDERS & folders
        or (len(parts) == 1 and suffix == ".md" and parts[0] not in PUBLIC_ROOT_MARKDOWN)
        or any(f.startswith(".") and f not in PUBLIC_HIDDEN_FOLDERS for f in folders)
    ):
        return "private file"
    if suffix in WEIGHT_SUFFIXES:
        return "weights or database"
    if suffix in IMAGE_SUFFIXES and not path.startswith(PUBLIC_IMAGE_FOLDER):
        return f"image outside {PUBLIC_IMAGE_FOLDER}"
    if parts[0] in {"data", "models"} and path not in ALLOWED_IN_IGNORED_FOLDERS:
        return "data or model file"
    return None


def git(repo: Path, *args: str) -> str:
    """Run a git command and return what it prints."""
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, encoding="utf-8"
    ).stdout


def committed_paths(repo: Path) -> set[str]:
    """List every path in the index and in all commits on all branches and tags."""
    # -z separates names with NUL, so spaces and non-ASCII names arrive unchanged.
    # -m also lists files that only a merge commit touched.
    history = git(
        repo, "log", "--all", "--root", "-m", "--no-renames", "--name-only", "--format=", "-z"
    )
    return {name for name in (history + git(repo, "ls-files", "-z")).split("\0") if name}


def notebooks_with_output(repo: Path) -> set[str]:
    """List notebooks that were committed or staged with output, in any version."""
    versions = set()
    for line in git(repo, "rev-list", "--all", "--objects").splitlines():
        blob, _, path = line.partition(" ")
        versions.add((blob, path))
    for entry in git(repo, "ls-files", "--stage", "-z").split("\0"):
        details, _, path = entry.partition("\t")
        if path:
            versions.add((details.split()[1], path))

    found = set()
    for blob, path in versions:
        if path.endswith(".ipynb") and path not in NOTEBOOKS_WITH_OUTPUT:
            cells = json.loads(git(repo, "cat-file", "blob", blob))["cells"]
            if any(cell.get("outputs") for cell in cells):
                found.add(path)
    return found


def main(repo: Path) -> int:
    """Print every problem and return the exit code."""
    paths = committed_paths(repo)
    problems = {path: reason for path in sorted(paths) if (reason := problem_with(path))}
    problems |= {path: "notebook with output" for path in sorted(notebooks_with_output(repo))}
    for path, reason in problems.items():
        print(f"{reason}: {path}")
    print(f"Checked {len(paths)} paths in git history: {len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(__file__).resolve().parents[1]))

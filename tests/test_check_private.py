import json
import subprocess

import pytest

from scripts.check_private import main, problem_with


@pytest.mark.parametrize(
    "path",
    [
        "NOTES.md",
        "docs/progress.md",
        "PROGRESS.md",
        "private/project_guide.md",
        ".vscode/settings.json",
        "data/mvtec_ad/screw/readme.txt",
        "models/screw/config.json",
        "results/bank.npz",
        "results/figures/screw.png",
    ],
)
def test_forbidden_paths(path):
    assert problem_with(path)


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "data/README.md",
        "models/model_card.md",
        "src/vision/data/manifest.py",
        "src/vision/models/patchcore.py",
        "results/benchmark.json",
        "docs/images/demo.gif",
        ".github/workflows/ci.yml",
        ".streamlit/config.toml",
    ],
)
def test_allowed_paths(path):
    assert problem_with(path) is None


@pytest.fixture
def git(tmp_path):
    def run(*args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    run("init")
    return run


def test_finds_a_file_that_was_deleted_later(tmp_path, git, capsys):
    (tmp_path / "README.md").write_text("hello")
    git("add", ".")
    git("commit", "-m", "clean")
    assert main(tmp_path) == 0

    (tmp_path / "NOTES.md").write_text("secret")
    git("add", ".")
    assert main(tmp_path) == 1  # staged only
    git("commit", "-m", "leak")
    git("rm", "NOTES.md")
    git("commit", "-m", "remove it")
    assert main(tmp_path) == 1  # gone from the folder, still in history
    assert "private file: NOTES.md" in capsys.readouterr().out


def test_finds_notebook_output_that_was_cleared_later(tmp_path, git, capsys):
    def commit(name, outputs):
        path = tmp_path / "notebooks" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"cells": [{"cell_type": "code", "outputs": outputs}]}))
        git("add", ".")

    commit("00_opencv_basics.ipynb", [{"output_type": "stream"}])  # drawn images, allowed
    commit("02_mvtec_eda.ipynb", [])
    git("commit", "-m", "clean")
    assert main(tmp_path) == 0

    commit("02_mvtec_eda.ipynb", [{"output_type": "display_data"}])
    assert main(tmp_path) == 1  # staged only
    git("commit", "-m", "leak")
    commit("02_mvtec_eda.ipynb", [])
    git("commit", "-m", "clear the output")
    assert main(tmp_path) == 1  # still in history
    assert "notebook with output: notebooks/02_mvtec_eda.ipynb" in capsys.readouterr().out

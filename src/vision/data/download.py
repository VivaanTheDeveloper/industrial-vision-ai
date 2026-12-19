"""Check the MVTec AD archive and unpack it.

The archive itself is downloaded by hand, because MVTec asks you to accept the licence on its site.
See data/README.md.
"""

import hashlib
import shutil
import tarfile
from pathlib import Path

from vision.config import load_config

# Computed from our own download on 2026-12-19, because MVTec's download page lists no checksum.
# It shows that a later download is the same file, not that the first one was correct. The image
# counts in checks.py cover that part.
ARCHIVE_SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"


def sha256_of(path: Path) -> str:
    """Hash a file. Two files have the same hash only if every byte is the same."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unpack(archive: Path, target: Path, expected_sha256: str = ARCHIVE_SHA256) -> bool:
    """Check and unpack the archive. Return False if the target folder already exists.

    Files go to a temporary folder that is renamed at the end. If unpacking is interrupted, no
    half-filled target folder is left behind that looks complete.
    """
    if target.exists():
        return False
    if not archive.exists():
        raise FileNotFoundError(f"{archive} is missing. data/README.md explains how to get it.")
    actual = sha256_of(archive)
    if actual != expected_sha256:
        raise ValueError(f"{archive.name} is damaged or a different version (SHA-256 {actual}).")

    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    with tarfile.open(archive) as tar:
        # The "data" filter refuses entries that would write outside the folder.
        tar.extractall(partial, filter="data")
    partial.rename(target)
    return True


def main() -> None:
    """Unpack the archive named in the settings."""
    data = load_config().data
    print(f"Checking and unpacking {data.archive.name}. This takes a few minutes.", flush=True)
    done = unpack(data.archive, data.root)
    print(f"Unpacked to {data.root}" if done else f"Already unpacked: {data.root}")


if __name__ == "__main__":
    main()

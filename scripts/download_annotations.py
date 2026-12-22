"""Download official COCO annotations and extract only the val2017 instances JSON."""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
MEMBER = "annotations/instances_val2017.json"


def valid_annotations(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return len(data["images"]) == 5000 and len(data["categories"]) == 80 and bool(data["annotations"])
    except (ValueError, KeyError, OSError):
        return False


def main() -> None:
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    destination = raw / "instances_val2017.json"
    archive = raw / "annotations_trainval2017.zip"
    if not valid_annotations(destination):
        archive_ok = False
        if archive.is_file():
            try:
                with zipfile.ZipFile(archive) as package:
                    archive_ok = MEMBER in package.namelist()
            except zipfile.BadZipFile:
                pass
        if not archive_ok:
            temporary = archive.with_suffix(".zip.part")
            print("Downloading official COCO annotations (about 241 MiB)...", flush=True)
            with urllib.request.urlopen(SOURCE, timeout=60) as response, temporary.open("wb") as output:
                expected = int(response.headers.get("Content-Length", 0))
                count = 0
                last = time.monotonic()
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    count += len(chunk)
                    if time.monotonic() - last >= 5:
                        print(f"Downloaded {count / 2**20:.1f} / {expected / 2**20:.1f} MiB", flush=True)
                        last = time.monotonic()
            if expected and count != expected:
                raise RuntimeError(f"Incomplete annotations download: {count}/{expected} bytes")
            with zipfile.ZipFile(temporary) as package:
                if MEMBER not in package.namelist():
                    raise RuntimeError("Official val2017 annotations were not found in the archive")
            temporary.replace(archive)
        with zipfile.ZipFile(archive) as package:
            # Exact known member; do not extract train data or the whole archive.
            extracted = package.read(MEMBER)
        temporary_json = destination.with_suffix(".json.part")
        temporary_json.write_bytes(extracted)
        if not valid_annotations(temporary_json):
            raise RuntimeError("Unexpected annotation structure or dataset size")
        temporary_json.replace(destination)
    metadata = {
        "source": SOURCE,
        "archive_member": MEMBER,
        "annotations": str(destination.relative_to(ROOT)),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "images_in_official_val2017": 5000,
        "category_definitions": 80,
    }
    (raw / "source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

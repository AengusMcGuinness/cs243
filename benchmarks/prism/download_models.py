"""Download the public controlled-profile checkpoints at immutable HF revisions."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


def download(destination):
    catalog = json.loads((Path(__file__).parent / "configs/model-candidates.json").read_text())
    records = []
    for model in catalog["candidates"]:
        if not model.get("download_files"):
            continue
        root = Path(destination) / model["repo"].split("/")[-1]
        root.mkdir(parents=True, exist_ok=True)
        for entry in model["download_files"]:
            path = root / entry["name"]
            expected = entry["sha256"] or (model["config_sha256"] if entry["name"] == "config.json" else None)
            if not path.exists():
                url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{entry['name']}"
                temporary = path.with_suffix(path.suffix + ".partial")
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as sink:
                    shutil.copyfileobj(response, sink, 8 * 1024**2)
                temporary.replace(path)
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024**2), b""):
                    digest.update(block)
            if path.stat().st_size != entry["size"] or (expected and digest.hexdigest() != expected):
                raise ValueError(f"Pinned model file failed integrity check: {path}")
            records.append({"repo": model["repo"], "revision": model["revision"],
                            "file": str(path), "sha256": digest.hexdigest()})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("/models"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = download(args.models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

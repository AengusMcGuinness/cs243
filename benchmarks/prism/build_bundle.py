"""Build a content-addressed deployment bundle, excluding logs/secrets/results."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from benchmarks.prism.workload import ROOT


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = sorted(p for p in (ROOT / "benchmarks/prism").rglob("*") if p.is_file()
                      and p.suffix in (".py", ".sh", ".json", ".jsonl", ".md", ".txt")
                      and "results" not in p.relative_to(ROOT).parts and "__pycache__" not in p.parts)
    selected += [ROOT / "benchmarks/__init__.py", ROOT / "papers/prism.pdf"]
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
    path = output / "harness.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for source in selected:
            archive.add(source, arcname=str(source.relative_to(ROOT)), recursive=False)
        payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo("harness-manifest.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"sha256": digest, "local_path": str(path.resolve()), "files": len(manifest),
              "bucket": "cs243-hybrid-060795944533-us-east-1",
              "key": f"artifacts/prism/harness-{digest}.tar.gz"}
    (output / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), indent=2))

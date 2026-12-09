"""Verify installed scientific data against release SHA256 manifests."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json

DEFAULT_MANIFESTS = (
    "RELEASE_MANIFEST.json",
    "RELEASE_MANIFEST_20261210.json",
)


def verify_manifest(root: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = []
    for relative, entry in manifest.items():
        parts = PurePosixPath(relative)
        path = (root / relative).resolve()
        if parts.is_absolute() or ".." in parts.parts or not path.is_relative_to(root):
            raise ValueError(f"Unsafe manifest path {relative!r}")
        if not path.is_file():
            failures.append({"path": relative, "error": "missing"})
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if path.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            failures.append({"path": relative, "error": "hash_or_size_mismatch"})
    return {"manifest": manifest_path.name, "files": len(manifest), "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--manifest", type=Path, action="append", help="Specific manifest JSON file(s) to verify.")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    if args.manifest:
        manifests = [m.resolve() for m in args.manifest]
    else:
        manifests = [root / name for name in DEFAULT_MANIFESTS if (root / name).is_file()]
    if not manifests:
        raise SystemExit(f"No release manifest found under {root}. Run scripts/fetch_release_data.py first.")

    reports = [verify_manifest(root, m) for m in manifests]
    total_files = sum(r["files"] for r in reports)
    all_failures = [f for r in reports for f in r["failures"]]
    summary = {
        "files": total_files,
        "manifests": reports,
        "failures": all_failures,
    }
    print(json.dumps(summary, indent=2))
    raise SystemExit(bool(all_failures))


if __name__ == "__main__":
    main()

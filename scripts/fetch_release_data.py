"""Download and verify the versioned PrismMHC scientific data releases."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import stat
import urllib.request
import zipfile

RELEASE_SPECS = {
    "manuscript-2026-11-16": {
        "assets": (
            "PrismMHC_Data_1_2.zip",
            "PrismMHC_Data_3_4.zip",
            "PrismMHC_Data_5.zip",
            "PrismMHC_Data_6.zip",
        ),
        "sums": "SHA256SUMS.txt",
        "manifest": "RELEASE_MANIFEST.json",
    },
    "manuscript-2026-12-10": {
        "assets": ("PrismMHC_NMI_Update_20261210.zip",),
        "sums": "SHA256SUMS_20261210.txt",
        "manifest": "RELEASE_MANIFEST_20261210.json",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _headers() -> dict[str, str]:
    headers = {"User-Agent": "PrismMHC-reproduction"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers=_headers())
    temporary = destination.with_name(destination.name + ".partial")
    with urllib.request.urlopen(request, timeout=180) as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 << 20)
    os.replace(temporary, destination)


def extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            mode = member.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                raise ValueError(f"Unsafe archive path {member.filename!r}")
            if not path.parts or path.parts[0] != "supplementary_data":
                raise ValueError(f"Unexpected archive root {member.filename!r}")
            if stat.S_ISLNK(mode):
                raise ValueError(f"Archive symlink {member.filename!r}")
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive path escapes destination {member.filename!r}")
        source.extractall(destination)


def fetch_release(repository: str, tag: str, data_dir: Path) -> None:
    spec = RELEASE_SPECS.get(tag)
    if spec is None:
        raise ValueError(f"Unsupported release tag {tag!r}; expected one of {sorted(RELEASE_SPECS)}")
    assets = spec["assets"]
    sums_name = spec["sums"]
    manifest_name = spec["manifest"]

    cache = data_dir / ".downloads" / tag
    cache.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.github.com/repos/{repository}/releases/tags/{tag}"
    request = urllib.request.Request(api_url, headers=_headers())
    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.load(response)
    urls = {asset["name"]: asset["browser_download_url"] for asset in release["assets"]}
    required = (*assets, sums_name, manifest_name)
    missing = [name for name in required if name not in urls]
    if missing:
        raise RuntimeError(f"Release {tag} is missing required assets: {missing}")

    download(urls[sums_name], cache / sums_name)
    expected = {}
    for line in (cache / sums_name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.lstrip("*")] = digest

    for name in assets:
        if name not in expected:
            raise RuntimeError(f"No checksum for {name} in {sums_name}")
        target = cache / name
        if not target.exists() or sha256(target) != expected[name]:
            print(f"[{tag}] Downloading {name}", flush=True)
            download(urls[name], target)
        if sha256(target) != expected[name]:
            raise RuntimeError(f"Checksum mismatch for {name}")
        extract(target, data_dir)
        print(f"[{tag}] Installed {name}", flush=True)

    manifest_target = data_dir / manifest_name
    download(urls[manifest_name], manifest_target)
    if manifest_name in expected and sha256(manifest_target) != expected[manifest_name]:
        raise RuntimeError(f"Checksum mismatch for {manifest_name}")
    print(f"[{tag}] Installed manifest {manifest_target.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="xcx319/PrismMHC")
    parser.add_argument(
        "--tag",
        default="all",
        choices=["all", "manuscript-2026-11-16", "manuscript-2026-12-10"],
        help="Release tag to download (default: all, fetching both base Data 1-6 and NMI update).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    tags = ["manuscript-2026-11-16", "manuscript-2026-12-10"] if args.tag == "all" else [args.tag]
    for tag in tags:
        fetch_release(args.repository, tag, args.data_dir)
    print(f"Data installed in {args.data_dir.resolve()}")


if __name__ == "__main__":
    main()

"""Download or verify a pinned NellozAir model pack. Python 3.11+, no pip dependencies."""
import argparse, hashlib, json, os, shutil, subprocess, tempfile, zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
REPO = "JxAgentReal/NellozAir"
TAG = "v0.26.0"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target(name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name or rel.parts[0] not in {
        "personal-13", "NellozAir-FastPath", "Nelloz-Neural-2.0", "research"
    }:
        raise ValueError(f"Unexpected model path {name}")
    path = ROOT / rel
    if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError(f"Unsafe destination {name}")
    return path


def verify(pack):
    bad = []
    for name, metadata in pack["files"].items():
        p = target(name)
        if not p.is_file() or p.stat().st_size != metadata["bytes"] or sha(p) != metadata["sha256"]:
            bad.append(name)
    return bad


def install(pack, offline, replace):
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".model-stage-") as temp:
        temp = Path(temp)
        archive = (offline or temp) / pack["asset"]
        if not offline:
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO,
                            "--pattern", pack["asset"], "--dir", str(temp)], check=True)
        if archive.stat().st_size != pack["bytes"] or sha(archive) != pack["sha256"]:
            raise ValueError(f"Incorrect archive hash for {archive.name}")
        items = []
        with zipfile.ZipFile(archive) as source:
            if sorted(source.namelist()) != sorted(pack["files"]):
                raise ValueError("Unexpected archive members")
            for name, meta in pack["files"].items():
                dest = target(name)
                if dest.exists():
                    if sha(dest) == meta["sha256"]:
                        continue
                    if not replace:
                        raise FileExistsError(f"Modified file {name}. Back it up before using --replace.")
                if source.getinfo(name).file_size != meta["bytes"]:
                    raise ValueError(name)
                staged = temp / str(len(items))
                with source.open(name) as stream, staged.open("xb") as output:
                    shutil.copyfileobj(stream, output)
                if sha(staged) != meta["sha256"]:
                    raise ValueError(name)
                items.append((staged, dest))
        for staged, dest in items:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, dest)


def main():
    packs = json.loads((ROOT / "models/manifest.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", choices=["all", "list", *packs], default="list", nargs="?")
    parser.add_argument("--from-dir", type=Path, help="Install downloaded release ZIPs offline")
    parser.add_argument("--verify", action="store_true", help="Only check the installed files")
    parser.add_argument("--replace", action="store_true", help="Replace modified model files")
    args = parser.parse_args()
    for name, pack in packs.items():
        if args.pack == "list":
            print(f"{name:16s} {len(pack['files']):3d} files   {pack['bytes']/1e6:7.1f} MB")
            continue
        if args.pack not in ("all", name):
            continue
        if not args.verify and verify(pack):
            install(pack, args.from_dir, args.replace)
        errors = verify(pack)
        if errors:
            raise SystemExit("Missing or modified files: " + ", ".join(errors))
        print(f"{name} verified ({len(pack['files'])} files)")


if __name__ == "__main__":
    main()


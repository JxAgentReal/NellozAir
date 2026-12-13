"""Start the independent BlueZ recorder for the local Studio."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--presence", type=Path, required=True)
    args = parser.parse_args()
    # Resolve relative Studio paths before the worker switches to FastPath.
    args.capture_dir = args.capture_dir.resolve()
    args.presence = args.presence.resolve()
    root = Path(__file__).resolve().parent
    work = root.parent
    sys.path.insert(0,str(work))
    from device import configuration
    config=configuration()
    fastpath = work / "NellozAir-FastPath"
    recorder = fastpath / "capture_windows.py"
    if not recorder.is_file():
        raise SystemExit("Der lokale FastPath-Recorder fehlt.")
    command = [sys.executable, "-B", "-X", "utf8", str(recorder), "--legacy-dir", str(work),
               "--studio-dir", str(args.capture_dir), "--studio-presence", str(args.presence),
               "--usb",config["usb"],"--name",config["name"],"--distro",config["distro"],"--user",config["user"]]
    firmware = args.capture_dir.parent / "intel-firmware"
    if all((firmware / f"ibt-0093-0291.{extension}").is_file() for extension in ("ddc", "sfi")):
        command.extend(("--firmware", str(firmware)))
    return subprocess.call(command, cwd=fastpath)


if __name__ == "__main__":
    raise SystemExit(main())

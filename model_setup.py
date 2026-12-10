"""Install the pinned Windows llama.cpp build and Liquid AI model locally."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from nelloz.lfm import MODEL_DIR, MODEL_FILE


FILES = (
    ("llama-b13023.zip",
     "https://github.com/ggml-org/llama.cpp/releases/download/b13023/llama-b13023-bin-win-cpu-x64.zip",
     25622384, "f82fe1590fae667387a3700be3f91430d489ef65ae8855db50af7112c7e903dd"),
    (MODEL_FILE,
     "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/" + MODEL_FILE + "?download=true",
     1049615680, "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"),
)
CHUNK = 8 * 1024 * 1024


def has_digest(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == expected


def download(filename, url, size, wanted):
    output = MODEL_DIR / filename
    if has_digest(output, wanted):
        return output
    pieces = MODEL_DIR / (filename + ".parts")
    pieces.mkdir(exist_ok=True)
    count = (size + CHUNK - 1) // CHUNK

    def fetch(index):
        start = index * CHUNK
        end = min(start + CHUNK, size) - 1
        target = pieces / str(index)
        if target.is_file() and target.stat().st_size == end - start + 1:
            return target
        temporary = target.with_suffix(".incomplete")
        for attempt in range(3):
            output = subprocess.run(
                ["curl.exe", "--fail", "--location", "--silent", "--show-error", "--http1.1",
                 "--connect-timeout", "10", "--max-time", "25", "--range", f"{start}-{end}",
                 "--output", str(temporary), "--write-out", "%{http_code} %{header_json}",
                 url + ("&" if "?" in url else "?") + f"nelloz_range={start}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
            )
            expected = f"bytes {start}-{end}/{size}"
            if (not output.returncode and output.stdout.startswith("206 ") and expected in output.stdout
                    and temporary.is_file() and temporary.stat().st_size == end - start + 1):
                temporary.replace(target)
                return target
        raise RuntimeError(f"Download unterbrochen bei Teil {index + 1} von {count}.")

    print(f"Lade {filename} ({size / 1e6:.0f} MB).", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        chunks = []
        for index, result in enumerate(pool.map(fetch, range(count)), 1):
            chunks.append(result)
            if index % 20 == 0 or index == count:
                print(f"{filename}: {index}/{count} Teile", flush=True)
    assembled = output.with_suffix(output.suffix + ".incomplete")
    with assembled.open("wb") as target:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, target, 1024 * 1024)
    if not has_digest(assembled, wanted):
        raise RuntimeError(f"SHA-256 stimmt für {filename} nicht.")
    assembled.replace(output)
    for chunk in chunks:
        chunk.unlink()
    return output


def main():
    if os.name != "nt":
        raise SystemExit("setup-lfm benötigt Windows x64.")
    MODEL_DIR.mkdir(exist_ok=True)
    runtime = download(*FILES[0])
    with ZipFile(runtime) as archive:
        destination = MODEL_DIR / "runtime"
        for item in archive.namelist():
            path = (destination / item).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise RuntimeError("Ungültiger Pfad im llama.cpp-Archiv.")
        archive.extractall(destination)
    download(*FILES[1])
    print("LFM3-1.7B ist lokal installiert. Test: nelloz.cmd lfm-check", flush=True)


if __name__ == "__main__":
    main()

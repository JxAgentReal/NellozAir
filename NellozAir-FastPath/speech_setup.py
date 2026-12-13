"""Install the pinned Parakeet TDT INT8 model for local FastPath dictation."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


MODEL_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
ARCHIVE = MODEL_NAME + ".tar.bz2"
SHA256 = "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9"
SOURCES = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + ARCHIVE,
    "https://huggingface.co/onemira/parakeet-tdt-0.6b-v3-onnx/resolve/"
    "31e8d59109341b5e6b31d3682ad87565dd13b4b1/" + ARCHIVE,
)
FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
DEFAULT = Path(__file__).resolve().parent / ".stt" / MODEL_NAME


def install(source, destination):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Die Parakeet-Datei stimmt nicht mit der freigegebenen Modellversion überein.")
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(f"Modellordner existiert bereits: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp, tarfile.open(source, "r:bz2") as bundle:
        staging = Path(temp) / "model"
        staging.mkdir()
        written = set()
        for item in bundle:
            if item.name.startswith(MODEL_NAME + "/"):
                name = item.name[len(MODEL_NAME) + 1:]
                if name in FILES and item.isfile():
                    with bundle.extractfile(item) as model, (staging / name).open("xb") as target:
                        shutil.copyfileobj(model, target)
                    written.add(name)
                    if len(written) == len(FILES):
                        break
        if written != set(FILES):
            raise ValueError("Das Archiv enthält nicht die vier erwarteten Modellkomponenten.")
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Bereits heruntergeladenes Originalarchiv")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if all((args.out / name).is_file() for name in FILES):
        print(f"Parakeet ist lokal verfügbar: {args.out}")
        return
    if args.archive:
        install(args.archive, args.out)
    else:
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / ARCHIVE
            for url in SOURCES:
                try:
                    print("Lade Parakeet TDT v3 INT8 (487 MB).", flush=True)
                    with urlopen(url, timeout=60) as source, archive.open("wb") as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
                    install(archive, args.out)
                    break
                except (OSError, ValueError) as error:
                    failure = error
            else:
                raise SystemExit(f"Parakeet konnte nicht installiert werden: {failure}")
    print(f"Parakeet lokal verfügbar: {args.out}")


if __name__ == "__main__":
    main()

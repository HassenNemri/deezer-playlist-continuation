"""Download the challenge data using a temporary personal code."""
import argparse
from getpass import getpass
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import re
import sys
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ORIGIN = "https://hackdeezer.unaite.fr"
USER_AGENT = "Unaite-Challenge-Dataset-Downloader/1.0"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def path_for(root, entry):
    path = PurePosixPath(entry["path"])
    url = urlsplit(entry["url"])
    if (path.is_absolute() or ".." in path.parts or "\\" in str(path)
        or url.scheme != "https" or url.netloc != "hackdeezer.unaite.fr"
        or not re.fullmatch(r"/download/[0-9a-f]{32}", url.path)
        or type(entry["size"]) is not int or entry["size"] < 1):
        raise ValueError("Invalid team manifest.")
    file = (root / path).resolve()
    if not file.is_relative_to(root):
        raise ValueError("Invalid output path.")
    return file


def valid(file, entry):
    if not file.is_file() or file.stat().st_size != entry["size"]:
        return False
    checksum = entry.get("sha256")
    if not checksum:
        return True
    digest = sha256()
    with file.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == checksum


def download(opener, root, entry):
    target = path_for(root, entry)
    if "checksum_url" in entry:
        if entry["checksum_url"] != entry["url"] + "&checksum=true":
            raise ValueError("Unexpected checksum URL.")
        request = Request(entry["checksum_url"], headers={"User-Agent": USER_AGENT})
        with opener.open(request, timeout=90) as response:
            checksum = json.load(response)["sha256"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid file checksum.")
        entry = {**entry, "sha256": checksum}
    if valid(target, entry):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ("." + entry["sha256"][:16] if "checksum_url" in entry else "") + ".part")
    if part.is_symlink():
        raise ValueError("Unsafe partial file.")
    size = entry["size"]
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink()
        offset = 0
    if offset < size:
        request = Request(entry["url"], headers={
            "Range": f"bytes={offset}-",
            "Accept-Encoding": "identity",
            "User-Agent": USER_AGENT,
        })
        with opener.open(request, timeout=90) as response:
            if response.status == 206:
                expected = f"bytes {offset}-{size - 1}/{size}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError("Unexpected response range.")
            elif response.status == 200:
                offset = 0
            else:
                raise ValueError("Unexpected download response.")
            with part.open("ab" if offset else "wb") as output:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    offset += len(block)
                    if offset > size:
                        raise ValueError("The download exceeds its expected size.")
                    output.write(block)
    if not valid(part, entry):
        if part.stat().st_size == size:
            part.unlink()
        raise OSError("Partial download or checksum mismatch.")
    part.replace(target)


def from_code(opener):
    prompt = "Code de téléchargement / Download code: "
    code = (getpass(prompt) if sys.stdin.isatty() else input(prompt)).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{48}", code):
        raise ValueError("The download code is invalid.")
    request = Request(ORIGIN + "/download-code/redeem", data=json.dumps({"code": code}).encode(),
                      headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
    with opener.open(request, timeout=30) as response:
        files = json.load(response)["datasets"]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="Use an existing JSON manifest instead of entering a code.")
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    parser.add_argument("--include-audio", action="store_true", help="Include the optional audio embeddings.")
    parser.add_argument("--only", choices=("playlists-training", "test-input", "tracks-training", "audio-embeddings"),
                        help="Download just one dataset family, including audio when explicitly selected.")
    args = parser.parse_args()
    try:
        opener = build_opener(NoRedirect())
        if args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if manifest.get("version") != 1:
                raise ValueError("Invalid team manifest.")
            files = manifest["files"]
        else:
            files = from_code(opener)
            if not args.only and not args.include_audio:
                files = [entry for entry in files if entry["slot"] != "audio-embeddings"]
        if args.only:
            files = [entry for entry in files if entry["slot"] == args.only]
        if not files:
            raise ValueError("No files are available for this team.")
        # Earlier releases used thousands of smaller shards matching the same globs.
        # Refuse to mix generations: DuckDB/PyArrow would otherwise read rows twice.
        expected = {path_for(args.output.resolve(), entry) for entry in files}
        for directory, prefix in {(p.parent, p.name.split("-part-")[0]) for p in expected if "-part-" in p.name}:
            if any(p not in expected for p in directory.glob(prefix + "-*.parquet")):
                parser.exit(1, "This directory contains an older dataset layout. Choose a fresh --output directory.\n")
        total = sum(entry["size"] for entry in files)
        print(f"{len(files)} Parquet files · {total / 2**30:.2f} GiB → {args.output}", flush=True)
        for index, entry in enumerate(files, 1):
            print(f"[{index}/{len(files)}] {entry['path']}", flush=True)
            for attempt in range(3):
                try:
                    download(opener, args.output.resolve(), entry)
                    break
                except HTTPError as error:
                    if error.code in (401, 403, 404):
                        parser.exit(1, "Generate new links from your team page and run the same command again.\n")
                    if attempt == 2:
                        raise
                except (OSError, HTTPException):
                    if attempt == 2:
                        raise
                sleep(2 ** attempt)
    except HTTPError as error:
        if error.code in (401, 403, 404):
            parser.exit(1, "Code or link expired. Generate a new code from your team page and run the command again.\n")
        parser.exit(1, f"Download server unavailable (HTTP {error.code}). Retry the same command.\n")
    except (EOFError, OSError, HTTPException, KeyError, TypeError, ValueError):
        parser.exit(1, "Download interrupted. Check your code or manifest, then run the same command again.\n")


if __name__ == "__main__":
    main()

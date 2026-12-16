#!/usr/bin/env python3
"""Publish wheels/sdists to a Hugging Face Static Space as a PEP 503 Simple Index.

Installers consume the index via:
    pip install tokenizers --extra-index-url https://huggingface-tokenizers-wheels.static.hf.space/simple/
"""

from __future__ import annotations

import argparse
import hashlib
import html
import os
import re
import tarfile
import zipfile
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

PACKAGE_NAME = "tokenizers"


class _SimpleIndexParser(HTMLParser):
    """Parse existing PEP 503 links into {filename: (sha256, requires_python)}."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: dict[str, tuple[str, str | None]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attr = dict(attrs)
        href = attr.get("href") or ""
        m = re.search(r"/([^/#]+)#sha256=([0-9a-fA-F]{64})$", href)
        if not m:
            return
        filename, digest = m.group(1), m.group(2).lower()
        self.entries[filename] = (digest, attr.get("data-requires-python"))


def parse_existing_index(content: str) -> dict[str, tuple[str, str | None]]:
    parser = _SimpleIndexParser()
    parser.feed(content)
    return parser.entries


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_requires_python(path: Path) -> str | None:
    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                if member.endswith(".dist-info/METADATA"):
                    msg = BytesParser().parsebytes(zf.read(member))
                    return msg.get("Requires-Python")
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.count("/") == 1 and member.name.endswith("/PKG-INFO"):
                    f = tf.extractfile(member)
                    if f is not None:
                        msg = BytesParser().parsebytes(f.read())
                        return msg.get("Requires-Python")
    return None


def render_root_index(package: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        '<head><meta name="pypi:repository-version" content="1.0"><title>Simple index</title></head>\n'
        "<body>\n"
        f'<a href="{html.escape(package)}/">{html.escape(package)}</a>\n'
        "</body>\n"
        "</html>\n"
    )


def render_package_index(
    repo_id: str,
    package: str,
    entries: dict[str, tuple[str, str | None]],
) -> str:
    lines = [
        "<!DOCTYPE html>",
        "<html>",
        f'<head><meta name="pypi:repository-version" content="1.0"><title>Links for {html.escape(package)}</title></head>',
        "<body>",
        f"<h1>Links for {html.escape(package)}</h1>",
    ]
    base = f"https://huggingface.co/spaces/{repo_id}/resolve/main/wheels"
    for filename in sorted(entries):
        digest, req_py = entries[filename]
        href = f"{base}/{filename}#sha256={digest}"
        req_attr = f' data-requires-python="{html.escape(req_py, quote=True)}"' if req_py else ""
        lines.append(f'<a href="{html.escape(href, quote=True)}"{req_attr}>{html.escape(filename)}</a><br/>')
    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


def render_landing_page(repo_id: str, package: str) -> str:
    host = repo_id.lower().replace("/", "-").replace("_", "-") + ".static.hf.space"
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        f"<head><title>{html.escape(package)} wheels</title></head>\n"
        "<body>\n"
        f"<h1>{html.escape(package)} wheel index</h1>\n"
        f"<pre>pip install {html.escape(package)} --extra-index-url https://{host}/simple/</pre>\n"
        f'<p><a href="simple/{html.escape(package)}/">PEP 503 Simple Index</a></p>\n'
        "</body>\n"
        "</html>\n"
    )


def publish(dist_dir: Path, repo_id: str, package: str, message: str, dry_run: bool) -> None:
    files = sorted(p for p in dist_dir.iterdir() if p.is_file() and (p.name.endswith(".whl") or p.name.endswith(".tar.gz")))
    if not files:
        raise SystemExit(f"No .whl or .tar.gz files found in {dist_dir}")

    new_entries = {p.name: (sha256_file(p), extract_requires_python(p)) for p in files}

    if dry_run:
        html_out = render_package_index(repo_id, package, new_entries)
        print(f"[dry-run] {len(files)} files -> {repo_id}")
        print(html_out)
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)

    existing_entries: dict[str, tuple[str, str | None]] = {}
    existing_paths: set[str] = set()
    try:
        existing_paths = set(api.list_repo_files(repo_id=repo_id, repo_type="space"))
        idx_path = f"simple/{package}/index.html"
        if idx_path in existing_paths:
            local_idx = api.hf_hub_download(repo_id=repo_id, filename=idx_path, repo_type="space")
            existing_entries = parse_existing_index(Path(local_idx).read_text(encoding="utf-8"))
    except (EntryNotFoundError, RepositoryNotFoundError):
        pass

    merged = dict(existing_entries)
    ops: list[CommitOperationAdd] = []
    for p in files:
        dest = f"wheels/{p.name}"
        if dest not in existing_paths:
            ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)))
            merged[p.name] = new_entries[p.name]
        elif p.name not in merged:
            merged[p.name] = new_entries[p.name]

    ops.extend(
        [
            CommitOperationAdd(
                path_in_repo="index.html",
                path_or_fileobj=render_landing_page(repo_id, package).encode("utf-8"),
            ),
            CommitOperationAdd(
                path_in_repo="simple/index.html",
                path_or_fileobj=render_root_index(package).encode("utf-8"),
            ),
            CommitOperationAdd(
                path_in_repo=f"simple/{package}/index.html",
                path_or_fileobj=render_package_index(repo_id, package, merged).encode("utf-8"),
            ),
        ]
    )

    info = api.create_commit(
        repo_id=repo_id,
        repo_type="space",
        operations=ops,
        commit_message=message,
    )
    print(f"Published {len(files)} files ({len(merged)} total in index) -> {info.commit_url}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dist-dir", type=Path, required=True)
    ap.add_argument("--repo-id", default="huggingface/tokenizers-wheels")
    ap.add_argument("--package", default=PACKAGE_NAME)
    ap.add_argument("--message", default="Publish tokenizers wheels")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    publish(args.dist_dir, args.repo_id, args.package, args.message, args.dry_run)


if __name__ == "__main__":
    main()

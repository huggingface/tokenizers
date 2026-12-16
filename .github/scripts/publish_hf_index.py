#!/usr/bin/env python3
"""Publish wheels/sdists to a Hugging Face Static Space as a PEP 503 Simple Index.

Installers consume the index via:
    pip install tokenizers --extra-index-url https://tokenizers-community-tokenizers-wheels.static.hf.space/simple/
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

PACKAGE_NAME = "tokenizers"
CLICKPY_URL = "https://sql-clickhouse.clickhouse.com/?user=demo"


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


def version_from_filename(filename: str, package: str = PACKAGE_NAME) -> str:
    prefix = re.escape(package.replace("-", "_"))
    m = re.match(rf"^{prefix}-([^-]+?)(?:\.tar\.gz|-.*\.whl)$", filename)
    return m.group(1) if m else "unknown"


def _version_sort_key(ver: str) -> tuple:
    # Sort descending by numeric release segments, pre-releases after final of same base.
    parts = [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", ver)]
    return tuple((0, p) if isinstance(p, int) else (1, p) for p in parts)


def fetch_clickpy_stats(package: str = PACKAGE_NAME, timeout: int = 15) -> dict[str, tuple[int, int]]:
    """Return {version: (downloads_30d, downloads_365d)} from ClickPy, or {} on failure."""
    safe_pkg = re.sub(r"[^a-zA-Z0-9._-]", "", package)
    sql = (
        "SELECT version, sumIf(count, date >= today() - 30) AS d30, sum(count) AS d365 "
        "FROM pypi.pypi_downloads_per_day_by_version "
        f"WHERE project = '{safe_pkg}' AND date >= today() - 365 "
        "GROUP BY version FORMAT JSONEachRow"
    )
    try:
        req = urllib.request.Request(CLICKPY_URL, data=sql.encode("utf-8"), method="POST")
        raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")
        out: dict[str, tuple[int, int]] = {}
        for line in raw.splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["version"]] = (int(r["d30"]), int(r["d365"]))
        return out
    except Exception:
        return {}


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


def render_landing_page(
    repo_id: str,
    package: str,
    entries: dict[str, tuple[str, str | None]],
    sizes: dict[str, int] | None = None,
    stats: dict[str, tuple[int, int]] | None = None,
) -> str:
    sizes = sizes or {}
    stats = stats or {}
    host = repo_id.lower().replace("/", "-").replace("_", "-") + ".static.hf.space"
    base = f"https://huggingface.co/spaces/{repo_id}/resolve/main/wheels"

    by_ver: dict[str, list[str]] = defaultdict(list)
    for fn in sorted(entries):
        by_ver[version_from_filename(fn, package)].append(fn)

    versions = sorted(by_ver, key=_version_sort_key, reverse=True)
    total_files = len(entries)
    total_bytes = sum(sizes.get(fn, 0) for fn in entries)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    rows: list[str] = []
    for ver in versions:
        fns = by_ver[ver]
        ver_bytes = sum(sizes.get(fn, 0) for fn in fns)
        size_str = f"{ver_bytes / 1e6:.1f} MB" if ver_bytes else "—"
        if ver in stats:
            d30, d365 = stats[ver]
            d30_str, d365_str = f"{d30:,}", f"{d365:,}"
        else:
            d30_str, d365_str = "—", "—"

        links = "".join(
            f'<li><a href="{html.escape(f"{base}/{fn}#sha256={entries[fn][0]}", quote=True)}">{html.escape(fn)}</a></li>'
            for fn in fns
        )
        rows.append(
            "<tr>"
            f"<td><details><summary><code>{html.escape(ver)}</code></summary><ul>{links}</ul></details></td>"
            f'<td class="num">{len(fns)}</td>'
            f'<td class="num">{size_str}</td>'
            f'<td class="num">{d30_str}</td>'
            f'<td class="num">{d365_str}</td>'
            "</tr>"
        )

    size_hdr = f" · {total_bytes / 1e9:.2f} GB" if total_bytes else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(package)} wheel index</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }}
  pre {{ padding: 0.75rem 1rem; border-radius: 6px; background: rgba(127,127,127,0.12); overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ padding: 0.45rem 0.6rem; border-bottom: 1px solid rgba(127,127,127,0.25); text-align: left; vertical-align: top; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  summary {{ cursor: pointer; }}
  details ul {{ margin: 0.4rem 0 0.2rem 1rem; padding: 0; font-size: 12px; }}
  .meta {{ opacity: 0.7; font-size: 13px; }}
</style>
</head>
<body>
<h1>{html.escape(package)} wheel index</h1>
<p class="meta">{len(versions)} releases · {total_files} files{size_hdr} · PyPI download stats via ClickPy · updated {updated}</p>
<pre>pip install {html.escape(package)} --extra-index-url https://{host}/simple/</pre>
<p><a href="simple/{html.escape(package)}/">PEP 503 Simple Index</a></p>
<table>
  <thead>
    <tr>
      <th>Version</th>
      <th class="num">Files</th>
      <th class="num">Size</th>
      <th class="num">PyPI DL (30d)</th>
      <th class="num">PyPI DL (1y)</th>
    </tr>
  </thead>
  <tbody>
    {"".join(rows)}
  </tbody>
</table>
</body>
</html>
"""


def publish(
    dist_dir: Path,
    repo_id: str,
    package: str,
    message: str,
    dry_run: bool,
    stats: dict[str, tuple[int, int]] | None = None,
) -> None:
    files = sorted(
        p for p in dist_dir.iterdir() if p.is_file() and (p.name.endswith(".whl") or p.name.endswith(".tar.gz"))
    )
    if not files:
        raise SystemExit(f"No .whl or .tar.gz files found in {dist_dir}")

    new_entries = {p.name: (sha256_file(p), extract_requires_python(p)) for p in files}
    new_sizes = {p.name: p.stat().st_size for p in files}

    if dry_run:
        html_out = render_package_index(repo_id, package, new_entries)
        print(f"[dry-run] {len(files)} files -> {repo_id}")
        print(html_out)
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)

    existing_entries: dict[str, tuple[str, str | None]] = {}
    existing_paths: set[str] = set()
    existing_sizes: dict[str, int] = {}
    try:
        for item in api.list_repo_tree(repo_id=repo_id, repo_type="space", recursive=True):
            existing_paths.add(item.path)
            if item.path.startswith("wheels/") and getattr(item, "size", None):
                existing_sizes[item.path.removeprefix("wheels/")] = int(item.size)
        idx_path = f"simple/{package}/index.html"
        if idx_path in existing_paths:
            local_idx = api.hf_hub_download(repo_id=repo_id, filename=idx_path, repo_type="space")
            existing_entries = parse_existing_index(Path(local_idx).read_text(encoding="utf-8"))
    except (EntryNotFoundError, RepositoryNotFoundError):
        pass

    merged = dict(existing_entries)
    merged_sizes = dict(existing_sizes)
    ops: list[CommitOperationAdd] = []
    for p in files:
        dest = f"wheels/{p.name}"
        if dest not in existing_paths:
            ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)))
            merged[p.name] = new_entries[p.name]
            merged_sizes[p.name] = new_sizes[p.name]
        elif p.name not in merged:
            merged[p.name] = new_entries[p.name]
            merged_sizes.setdefault(p.name, new_sizes[p.name])

    dl_stats = stats if stats is not None else fetch_clickpy_stats(package)

    ops.extend(
        [
            CommitOperationAdd(
                path_in_repo="index.html",
                path_or_fileobj=render_landing_page(repo_id, package, merged, merged_sizes, dl_stats).encode("utf-8"),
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
    ap.add_argument("--repo-id", default="tokenizers-community/tokenizers-wheels")
    ap.add_argument("--package", default=PACKAGE_NAME)
    ap.add_argument("--message", default="Publish tokenizers wheels")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    publish(args.dist_dir, args.repo_id, args.package, args.message, args.dry_run)


if __name__ == "__main__":
    main()

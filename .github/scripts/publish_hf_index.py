#!/usr/bin/env python3
"""Publish wheels/sdists to a Hugging Face Dataset + Static Space PEP 503 Simple Index.

Binary files live in a Dataset repo (no 1 GB Space cap), while the Static Space serves
only the tiny HTML index (`simple/tokenizers/index.html`) and landing page (`index.html`).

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
DEFAULT_REPO_ID = "tokenizers-community/tokenizers-wheels"
CLICKPY_URL = "https://sql-clickhouse.clickhouse.com/?user=demo"
ARCH_COLS = ("lin_x64", "lin_arm", "win64", "mac_arm", "mac_x64", "musl", "exotic", "sdist")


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
    parts = [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", ver)]
    return tuple((0, p) if isinstance(p, int) else (1, p) for p in parts)


def _clickpy_query(sql: str, timeout: int = 45) -> list[dict]:
    req = urllib.request.Request(CLICKPY_URL, data=sql.encode("utf-8"), method="POST")
    raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def fetch_clickpy_stats(package: str = PACKAGE_NAME, timeout: int = 30) -> dict[str, tuple[int, int]]:
    """Return {version: (downloads_30d, downloads_365d)} from ClickPy, or {} on failure."""
    safe_pkg = re.sub(r"[^a-zA-Z0-9._-]", "", package)
    sql = (
        "SELECT version, sumIf(count, date >= today() - 30) AS d30, sum(count) AS d365 "
        "FROM pypi.pypi_downloads_per_day_by_version "
        f"WHERE project = '{safe_pkg}' AND date >= today() - 365 "
        "GROUP BY version FORMAT JSONEachRow"
    )
    try:
        return {r["version"]: (int(r["d30"]), int(r["d365"])) for r in _clickpy_query(sql, timeout)}
    except Exception:
        return {}


def fetch_clickpy_arch_stats(package: str = PACKAGE_NAME, timeout: int = 90) -> dict[str, dict[str, int]]:
    """Return {version: {arch_col: real_pkg_mgr_30d_installs}} from ClickPy, or {} on failure."""
    safe_pkg = re.sub(r"[^a-zA-Z0-9._-]", "", package)
    sql = f"""
    SELECT
        version,
        multiIf(
            endsWith(filename, '.tar.gz'), 'sdist',
            position(filename, 'pp3') > 0 OR position(filename, 'ppc64le') > 0 OR position(filename, 's390x') > 0
              OR position(filename, 'armv7l') > 0 OR position(filename, 'i686') > 0
              OR position(filename, 'riscv64') > 0 OR position(filename, 'win32') > 0, 'exotic',
            position(filename, 'manylinux') > 0 AND position(filename, 'x86_64') > 0, 'lin_x64',
            position(filename, 'manylinux') > 0 AND position(filename, 'aarch64') > 0, 'lin_arm',
            position(filename, 'musllinux') > 0, 'musl',
            position(filename, 'win_amd64') > 0 OR position(filename, 'win_arm64') > 0, 'win64',
            position(filename, 'macosx') > 0 AND position(filename, 'arm64') > 0, 'mac_arm',
            position(filename, 'macosx') > 0 AND position(filename, 'x86_64') > 0, 'mac_x64',
            'other'
        ) AS arch,
        count() AS dl
    FROM pypi.pypi
    WHERE project = '{safe_pkg}'
      AND date >= today() - 30
      AND installer IN ('pip', 'uv', 'poetry', 'pdm', 'pipenv')
    GROUP BY version, arch
    FORMAT JSONEachRow
    """
    try:
        out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in _clickpy_query(sql, timeout):
            out[r["version"]][r["arch"]] += int(r["dl"])
        return {k: dict(v) for k, v in out.items()}
    except Exception:
        return {}


def fetch_pypi_sizes(package: str = PACKAGE_NAME, timeout: int = 20) -> dict[str, int]:
    try:
        data = json.loads(urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=timeout).read())
        return {v: sum(f["size"] for f in fs) for v, fs in data["releases"].items()}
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
    dataset_repo_id: str,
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
    base = f"https://huggingface.co/datasets/{dataset_repo_id}/resolve/main/wheels"
    for filename in sorted(entries):
        digest, req_py = entries[filename]
        href = f"{base}/{filename}#sha256={digest}"
        req_attr = f' data-requires-python="{html.escape(req_py, quote=True)}"' if req_py else ""
        lines.append(f'<a href="{html.escape(href, quote=True)}"{req_attr}>{html.escape(filename)}</a><br/>')
    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


def _fmt_num(val: int | None) -> str:
    return f"{val:,}" if val is not None else "—"


def render_landing_page(
    space_repo_id: str,
    dataset_repo_id: str,
    package: str,
    entries: dict[str, tuple[str, str | None]],
    sizes: dict[str, int] | None = None,
    stats: dict[str, tuple[int, int]] | None = None,
    arch_stats: dict[str, dict[str, int]] | None = None,
    pypi_sizes: dict[str, int] | None = None,
) -> str:
    sizes = sizes or {}
    stats = stats or {}
    arch_stats = arch_stats or {}
    pypi_sizes = pypi_sizes or {}
    host = space_repo_id.lower().replace("/", "-").replace("_", "-") + ".static.hf.space"
    base = f"https://huggingface.co/datasets/{dataset_repo_id}/resolve/main/wheels"

    by_ver: dict[str, list[str]] = defaultdict(list)
    for fn in sorted(entries):
        by_ver[version_from_filename(fn, package)].append(fn)

    hosted_versions = sorted(by_ver, key=_version_sort_key, reverse=True)
    hosted_set = set(hosted_versions)
    total_files = len(entries)
    total_bytes = sum(sizes.get(fn, 0) for fn in entries)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    hosted_rows: list[str] = []
    for ver in hosted_versions:
        fns = by_ver[ver]
        ver_bytes = sum(sizes.get(fn, 0) for fn in fns)
        size_str = f"{ver_bytes / 1e6:.1f} MB" if ver_bytes else "—"
        d30, d365 = stats.get(ver, (None, None))
        a = arch_stats.get(ver)
        real_tot = sum(a.values()) if a is not None else None
        arch_cells = "".join(f'<td class="num">{_fmt_num(a.get(c, 0) if a is not None else None)}</td>' for c in ARCH_COLS)
        links = "".join(
            f'<li><a href="{html.escape(f"{base}/{fn}#sha256={entries[fn][0]}", quote=True)}">{html.escape(fn)}</a></li>'
            for fn in fns
        )
        hosted_rows.append(
            "<tr>"
            f"<td><details><summary><code>{html.escape(ver)}</code></summary><ul>{links}</ul></details></td>"
            f'<td class="num">{len(fns)}</td>'
            f'<td class="num">{size_str}</td>'
            f'<td class="num">{_fmt_num(d30)}</td>'
            f'<td class="num">{_fmt_num(d365)}</td>'
            f'<td class="num"><strong>{_fmt_num(real_tot)}</strong></td>'
            f"{arch_cells}"
            "</tr>"
        )

    # Second table: all live PyPI versions sorted by 30d real pip/uv installs
    pypi_section = ""
    if pypi_sizes and arch_stats:
        pypi_items = []
        for v, sz in pypi_sizes.items():
            a = arch_stats.get(v, {})
            pypi_items.append((sum(a.values()), sz, v, a))
        pypi_items.sort(key=lambda x: (-x[0], -x[1]))
        pypi_total_gb = sum(pypi_sizes.values()) / 1e9
        pypi_rows: list[str] = []
        for real_tot, sz, v, a in pypi_items:
            d30, d365 = stats.get(v, (None, None))
            badge = ' <span class="badge">hosted</span>' if v in hosted_set else ""
            arch_cells = "".join(f'<td class="num">{a.get(c, 0):,}</td>' for c in ARCH_COLS)
            pypi_rows.append(
                "<tr>"
                f"<td><code>{html.escape(v)}</code>{badge}</td>"
                f'<td class="num">{sz / 1e6:.1f} MB</td>'
                f'<td class="num">{_fmt_num(d30)}</td>'
                f'<td class="num">{_fmt_num(d365)}</td>'
                f'<td class="num"><strong>{real_tot:,}</strong></td>'
                f"{arch_cells}"
                "</tr>"
            )
        arch_hdrs = "".join(f'<th class="num">{c}</th>' for c in ARCH_COLS)
        pypi_section = f"""
<h2>All live PyPI releases — real package installs (30d)</h2>
<p class="meta">{len(pypi_items)} live versions on PyPI · {pypi_total_gb:.2f} GB total · filtered to <code>pip</code>/<code>uv</code>/<code>poetry</code>/<code>pdm</code>/<code>pipenv</code> (excludes mirrors, Bandersnatch, Bazel, bots). <code>exotic</code> = pypy, ppc64le, s390x, armv7l, i686, riscv64, win32.</p>
<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Version</th>
      <th class="num">PyPI MB</th>
      <th class="num">All DL 30d</th>
      <th class="num">All DL 1y</th>
      <th class="num">pip/uv 30d</th>
      {arch_hdrs}
    </tr>
  </thead>
  <tbody>
    {"".join(pypi_rows)}
  </tbody>
</table>
</div>
"""

    arch_hdrs = "".join(f'<th class="num">{c}</th>' for c in ARCH_COLS)
    size_hdr = f" · {total_bytes / 1e9:.2f} GB" if total_bytes else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(package)} wheel index</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1280px; margin: 2rem auto; padding: 0 1rem; }}
  pre {{ padding: 0.75rem 1rem; border-radius: 6px; background: rgba(127,127,127,0.12); overflow-x: auto; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ padding: 0.35rem 0.5rem; border-bottom: 1px solid rgba(127,127,127,0.22); text-align: left; vertical-align: top; white-space: nowrap; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  summary {{ cursor: pointer; }}
  details ul {{ margin: 0.4rem 0 0.2rem 1rem; padding: 0; font-size: 12px; }}
  .meta {{ opacity: 0.72; font-size: 13px; }}
  .badge {{ font-size: 11px; padding: 1px 5px; border-radius: 4px; background: rgba(46,160,67,0.2); }}
</style>
</head>
<body>
<h1>{html.escape(package)} wheel index</h1>
<p class="meta">{len(hosted_versions)} hosted releases · {total_files} files{size_hdr} · wheels stored in <a href="https://huggingface.co/datasets/{html.escape(dataset_repo_id)}">dataset {html.escape(dataset_repo_id)}</a> · stats via ClickPy · updated {updated}</p>
<pre>pip install {html.escape(package)} --extra-index-url https://{host}/simple/</pre>
<p><a href="simple/{html.escape(package)}/">PEP 503 Simple Index</a></p>

<h2>Hosted releases</h2>
<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Version</th>
      <th class="num">Files</th>
      <th class="num">Size</th>
      <th class="num">All DL 30d</th>
      <th class="num">All DL 1y</th>
      <th class="num">pip/uv 30d</th>
      {arch_hdrs}
    </tr>
  </thead>
  <tbody>
    {"".join(hosted_rows)}
  </tbody>
</table>
</div>
{pypi_section}
</body>
</html>
"""


def publish(
    dist_dir: Path | None,
    space_repo_id: str,
    dataset_repo_id: str,
    package: str,
    message: str,
    dry_run: bool,
    stats: dict[str, tuple[int, int]] | None = None,
    arch_stats: dict[str, dict[str, int]] | None = None,
    pypi_sizes: dict[str, int] | None = None,
) -> None:
    files: list[Path] = []
    if dist_dir is not None:
        files = sorted(
            p for p in dist_dir.iterdir() if p.is_file() and (p.name.endswith(".whl") or p.name.endswith(".tar.gz"))
        )
        if not files:
            raise SystemExit(f"No .whl or .tar.gz files found in {dist_dir}")

    new_entries = {p.name: (sha256_file(p), extract_requires_python(p)) for p in files}
    new_sizes = {p.name: p.stat().st_size for p in files}

    if dry_run:
        html_out = render_package_index(dataset_repo_id, package, new_entries)
        print(f"[dry-run] {len(files)} files -> dataset={dataset_repo_id}, space={space_repo_id}")
        print(html_out)
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=dataset_repo_id, repo_type="dataset", exist_ok=True)
    api.create_repo(repo_id=space_repo_id, repo_type="space", space_sdk="static", exist_ok=True)

    existing_dataset_paths: set[str] = set()
    existing_sizes: dict[str, int] = {}
    try:
        for item in api.list_repo_tree(repo_id=dataset_repo_id, path_in_repo="wheels", repo_type="dataset", recursive=True):
            existing_dataset_paths.add(item.path)
            if getattr(item, "size", None):
                existing_sizes[item.path.removeprefix("wheels/")] = int(item.size)
    except (EntryNotFoundError, RepositoryNotFoundError):
        pass

    existing_entries: dict[str, tuple[str, str | None]] = {}
    try:
        idx_path = f"simple/{package}/index.html"
        local_idx = api.hf_hub_download(repo_id=space_repo_id, filename=idx_path, repo_type="space")
        existing_entries = parse_existing_index(Path(local_idx).read_text(encoding="utf-8"))
    except (EntryNotFoundError, RepositoryNotFoundError):
        pass

    merged = dict(existing_entries)
    merged_sizes = dict(existing_sizes)
    ds_ops: list[CommitOperationAdd] = []
    for p in files:
        dest = f"wheels/{p.name}"
        if dest not in existing_dataset_paths:
            ds_ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)))
            merged[p.name] = new_entries[p.name]
            merged_sizes[p.name] = new_sizes[p.name]
        elif p.name not in merged:
            merged[p.name] = new_entries[p.name]
            merged_sizes.setdefault(p.name, new_sizes[p.name])

    if ds_ops:
        ds_info = api.create_commit(
            repo_id=dataset_repo_id,
            repo_type="dataset",
            operations=ds_ops,
            commit_message=message,
        )
        print(f"Uploaded {len(ds_ops)} binary files -> {ds_info.commit_url}", flush=True)

    dl_stats = stats if stats is not None else fetch_clickpy_stats(package)
    dl_arch = arch_stats if arch_stats is not None else fetch_clickpy_arch_stats(package)
    p_sizes = pypi_sizes if pypi_sizes is not None else fetch_pypi_sizes(package)

    space_ops = [
        CommitOperationAdd(
            path_in_repo="index.html",
            path_or_fileobj=render_landing_page(
                space_repo_id, dataset_repo_id, package, merged, merged_sizes, dl_stats, dl_arch, p_sizes
            ).encode("utf-8"),
        ),
        CommitOperationAdd(
            path_in_repo="simple/index.html",
            path_or_fileobj=render_root_index(package).encode("utf-8"),
        ),
        CommitOperationAdd(
            path_in_repo=f"simple/{package}/index.html",
            path_or_fileobj=render_package_index(dataset_repo_id, package, merged).encode("utf-8"),
        ),
    ]
    sp_info = api.create_commit(
        repo_id=space_repo_id,
        repo_type="space",
        operations=space_ops,
        commit_message=message,
    )
    print(f"Updated index ({len(merged)} total files) -> {sp_info.commit_url}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dist-dir", type=Path, default=None, help="Directory with .whl/.tar.gz files (omit to refresh index/stats only)")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Static Space repo id (also default for --dataset-repo-id)")
    ap.add_argument("--dataset-repo-id", default=None, help="Dataset repo id for binary wheel storage (default: same as --repo-id)")
    ap.add_argument("--package", default=PACKAGE_NAME)
    ap.add_argument("--message", default="Publish tokenizers wheels")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    publish(args.dist_dir, args.repo_id, args.dataset_repo_id or args.repo_id, args.package, args.message, args.dry_run)


if __name__ == "__main__":
    main()

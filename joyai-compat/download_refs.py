"""Download the missing built-in reference images (deploy/rv2v_reference) from upstream.

The UI's 36 preset "参考图" cards are served from deploy/rv2v_reference/{ip,thumbnails}
via /reference-images/<uuid>; that asset folder was not part of the earlier code
snapshot, so every card returned 404. This fills it in from jsDelivr (fallback:
gh-proxy raw) and verifies each file's git blob sha1 against tree.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
RESEARCH = WORKSPACE / "joyai-research"
DEPLOY = RESEARCH / "repo" / "deploy"
TREE = RESEARCH / "tree.json"
REPO = "jd-opensource/JoyAI-Video-Edit"
BRANCH = "main"

SOURCES = [
    "https://cdn.jsdelivr.net/gh/{repo}@{branch}/{path}",
    "https://gh-proxy.com/https://raw.githubusercontent.com/{repo}/{branch}/{path}",
]


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch(entry: dict) -> tuple[str, str]:
    rel = entry["path"]
    # tree paths are repo-relative (deploy/rv2v_reference/...); DEPLOY is already repo/deploy
    dest = DEPLOY / rel.removeprefix("deploy/")
    if dest.is_file() and dest.stat().st_size == entry["size"] and blob_sha1(dest.read_bytes()) == entry["sha"]:
        return rel, "cached"
    last_err = None
    for attempt in range(3):
        for tpl in SOURCES:
            url = tpl.format(repo=REPO, branch=BRANCH, path=rel)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if len(data) != entry["size"]:
                    raise IOError(f"size {len(data)} != {entry['size']}")
                if blob_sha1(data) != entry["sha"]:
                    raise IOError("sha mismatch")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                return rel, "ok"
            except Exception as exc:  # noqa: BLE001
                last_err = f"{url} -> {exc!r}"
        time.sleep(2)
    return rel, f"FAILED: {last_err}"


def main() -> None:
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    entries = [e for e in tree if e.get("type") == "blob" and e["path"].startswith("deploy/rv2v_reference/")]
    print(f"[refs] {len(entries)} files, {sum(e['size'] for e in entries) / 1e6:.1f} MB -> {DEPLOY / 'rv2v_reference'}", flush=True)
    failed = []
    done = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(fetch, e) for e in entries]
        for fut in as_completed(futs):
            rel, status = fut.result()
            done += 1
            if status.startswith("FAILED"):
                failed.append((rel, status))
                print(f"[refs] {done}/{len(entries)} {rel}: {status}", flush=True)
            elif status == "ok":
                print(f"[refs] {done}/{len(entries)} {rel}: ok", flush=True)
    print(f"[refs] done: {len(entries) - len(failed)} ok, {len(failed)} failed", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

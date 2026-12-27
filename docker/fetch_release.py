#!/usr/bin/env python3
"""Fetch part of the public SurgSync release (CC-BY-NC-4.0) without an account.

fetch_release.py <data dir> [<episode path> ...]
All files other than videos (155 MB) are fetched, plus the videos of the
episodes named, e.g. online_data/episodes/tissue_manipulation/73/
Finished files are kept, so the same command continues an interrupted download.
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = "https://huggingface.co"
REPO = "datasets/jackzhy/surgsync"


def tree():
    url = f"{BASE}/api/{REPO}/tree/main?recursive=true&limit=1000"
    files = []
    while url:
        reply = requests.get(url, timeout=60)
        reply.raise_for_status()
        files += [x for x in json.loads(reply.text) if x["type"] == "file"]
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', reply.headers.get("Link", ""))
        url = nxt.group(1) if nxt else None
    return files


def fetch(root, item):
    dst = os.path.join(root, item["path"])
    if os.path.exists(dst) and os.path.getsize(dst) == item["size"]:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE}/{REPO}/resolve/main/" + urllib.parse.quote(item["path"])
    for attempt in range(8):
        try:
            digest = hashlib.sha256()
            with requests.get(url, stream=True, timeout=60) as reply:
                if reply.status_code in (401, 403):
                    raise SystemExit(f"access refused: {url}")
                if reply.status_code == 429:    # request limit of the site: wait as it asks
                    wait = reply.headers.get("Retry-After", "")
                    wait = min(int(wait), 600) if wait.isdigit() else 60
                    print(f"request limit reached, waiting {wait} s", flush=True)
                    time.sleep(wait)
                reply.raise_for_status()
                with open(dst + ".part", "wb") as out:
                    for block in reply.iter_content(1 << 20):
                        out.write(block)
                        digest.update(block)
            if "lfs" in item and digest.hexdigest() != item["lfs"]["oid"]:
                raise OSError("SHA-256 differs")
            os.replace(dst + ".part", dst)
            return
        except (OSError, requests.RequestException) as err:
            print("retry", item["path"], err, flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"cannot fetch {item['path']}")


def main():
    root, episodes = sys.argv[1], sys.argv[2:]
    todo = [x for x in tree()
            if not x["path"].endswith(".mkv")
            or any(x["path"].startswith(e) for e in episodes)]
    print(len(todo), "files,", round(sum(x["size"] for x in todo) / 1e9, 2), "GB")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda x: fetch(root, x), todo))
    print("done")


if __name__ == "__main__":
    main()

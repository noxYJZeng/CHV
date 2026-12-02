"""Archive and restore the Stage-1 model weights as assets of a GitHub release of this repository.

Weights are not in git. The release (default tag `stage1-weights`) holds every model the Stage-1 reports were
computed with: pi_0 (warm-start SFT of Qwen3-1.7B; actor, scorer and SFT writer) and the evaluated LoRA adapter of
each of the 14 writer runs (update_100; update_50 for same_question / trajectory) with the run's config and log.
Release assets must be < 2 GiB, so larger files are split into byte ranges; `fetch` concatenates them, which
restores the exact original bytes, and checks every file against its sha256.

  python -m chv.scripts.archive_weights pack   --data $DATA --stage /path/stage   # where the weights are (ICE)
  python -m chv.scripts.archive_weights upload --stage /path/stage               # where `gh` is logged in
  python -m chv.scripts.archive_weights verify --stage /path/stage               # remote assets == staged files
  python -m chv.scripts.archive_weights fetch  --data $DATA                      # restore into the $DATA layout

`pack` checks every file against the sha256 recorded by the evaluation jobs (results/**/inputs.sha256) and writes
`weights_manifest.json` (file -> sha256, size, asset parts); commit it as results/weights_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

TAG = "stage1-weights"
PART = 1900 * 1024 * 1024  # < 2 GiB per release asset
PI0_DIR = "models/qwen3-1.7b-chv-sft"
WRITERS = {**{f"writer_{m}_s{s}{t}": "update_100" for m in ("chv", "likelihood") for s in (17, 29, 43) for t in ("", "_fixbank")},
           "writer_same_question_s17": "update_50", "writer_trajectory_s17": "update_50"}
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/weights_manifest.json"
NOTES = """Model weights of CHV Stage 1 (not in git). Restore with
`python -m chv.scripts.archive_weights fetch --data $DATA` (checks sha256 against results/weights_manifest.json).

- pi0__*: pi_0, the warm-start SFT of Qwen3-1.7B (actor, frozen scorer and SFT writer); large files are split into
  .partNN byte ranges.
- writer_<run>__<update>__*: the evaluated LoRA adapter of each writer run on pi_0, with the run's config.json and
  log.jsonl. See chv/README.md and chv/STAGE1_RESULTS.md on branch project.
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def files(data: Path) -> List[Tuple[str, Path]]:
    """(path relative to $DATA, local file) for everything archived."""
    out = [(f"{PI0_DIR}/{p.name}", p) for p in sorted((data / PI0_DIR).iterdir()) if p.is_file()]
    for run, upd in WRITERS.items():
        r = data / "chv/runs" / run
        out += [(f"chv/runs/{run}/{n}", r / n) for n in ("config.json", "log.jsonl")]
        out += [(f"chv/runs/{run}/{upd}/{p.name}", p) for p in sorted((r / upd).iterdir()) if p.is_file()]
    missing = [str(p) for _, p in out if not p.is_file()]
    if missing:
        raise SystemExit(f"missing local files: {missing}")
    return out


def asset_name(rel: str) -> str:
    rel = rel.replace(PI0_DIR + "/", "pi0/").replace("chv/runs/", "")
    return rel.replace("/", "__")


def recorded_hashes() -> Dict[str, set]:
    """sha256 recorded by the evaluation and training jobs, keyed by path relative to $DATA."""
    rec: Dict[str, set] = {}
    for f in ROOT.glob("results/**/inputs.sha256"):
        for line in f.read_text().splitlines():
            h, _, p = line.strip().partition("  ")
            for key in (PI0_DIR + "/", "chv/runs/writer_"):
                if key in p:
                    rel = key + p.split(key, 1)[1]
                    rec.setdefault(rel, set()).add(h)
    return rec


def pack(data: Path, stage: Path) -> None:
    stage.mkdir(parents=True, exist_ok=True)
    rec = recorded_hashes()
    entries, bad, n_rec = [], [], 0
    for rel, p in files(data):
        h, size = sha256(p), p.stat().st_size
        if rel in rec:
            n_rec += 1
            if rec[rel] != {h}:
                bad.append(f"{rel}: sha256 {h[:12]} differs from recorded {sorted(rec[rel])}")
        parts = []
        name = asset_name(rel)
        with open(p, "rb") as f:
            for i in range(max(1, -(-size // PART))):
                part = name if size <= PART else f"{name}.part{i:02d}"
                chunk = f.read(PART)
                (stage / part).write_bytes(chunk)
                parts.append({"asset": part, "sha256": hashlib.sha256(chunk).hexdigest(), "size": len(chunk)})
        entries.append({"path": rel, "sha256": h, "size": size, "parts": parts})
    archived = {e["path"] for e in entries}
    unarchived = sorted(r for r in rec if r not in archived)
    if unarchived:
        bad.append(f"recorded inputs not archived: {unarchived}")
    if bad:
        raise SystemExit("PACK FAILED\n  " + "\n  ".join(bad))
    manifest = {"tag": TAG, "files": entries}
    (stage / "weights_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"packed {len(entries)} files ({sum(e['size'] for e in entries) / 1e9:.2f} GB, "
          f"{sum(len(e['parts']) for e in entries)} assets) into {stage}; {n_rec} match the recorded hashes")


def gh(*args: str, capture: bool = False) -> str:
    r = subprocess.run(["gh", *args], check=True, text=True, capture_output=capture, cwd=ROOT)
    return r.stdout if capture else ""


def remote_assets(tag: str) -> Dict[str, dict]:
    repo = os.environ.get("GH_REPO") or gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner", capture=True).strip()
    rid = gh("api", f"repos/{repo}/releases/tags/{tag}", "-q", ".id", capture=True).strip()
    out = gh("api", "--paginate", f"repos/{repo}/releases/{rid}/assets?per_page=100", "-q", ".[] | @json", capture=True)
    return {a["name"]: a for a in map(json.loads, out.splitlines()) if a}


def upload(stage: Path, tag: str) -> None:
    m = json.loads((stage / "weights_manifest.json").read_text())
    if subprocess.run(["gh", "release", "view", tag], cwd=ROOT, capture_output=True).returncode != 0:
        gh("release", "create", tag, "--title", "CHV Stage 1 model weights", "--notes", NOTES, "--target", "stage1")
    have = remote_assets(tag)
    todo = [p["asset"] for e in m["files"] for p in e["parts"] if have.get(p["asset"], {}).get("size") != p["size"]]
    for a in todo:  # one at a time, so an interrupted upload resumes with the missing assets
        gh("release", "upload", tag, str(stage / a), "--clobber")
        print("uploaded", a, flush=True)
    gh("release", "upload", tag, str(stage / "weights_manifest.json"), "--clobber")
    verify(stage, tag)


def verify(stage: Path, tag: str) -> None:
    m = json.loads((stage / "weights_manifest.json").read_text())
    have = remote_assets(tag)
    bad = []
    for e in m["files"]:
        for p in e["parts"]:
            a = have.get(p["asset"])
            if a is None:
                bad.append(f"{p['asset']}: not uploaded")
            elif a["size"] != p["size"] or (a.get("digest") and a["digest"] != f"sha256:{p['sha256']}"):
                bad.append(f"{p['asset']}: remote size/digest differs")
    if bad:
        raise SystemExit("VERIFY FAILED\n  " + "\n  ".join(bad))
    n = sum(len(e["parts"]) for e in m["files"])
    digests = sum(1 for e in m["files"] for p in e["parts"] if have[p["asset"]].get("digest"))
    print(f"VERIFIED: {n} assets of release {tag} match the staged files (size; sha256 digest for {digests})")


def fetch(data: Path, tag: str) -> None:
    m = json.loads(MANIFEST.read_text())
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        gh("release", "download", tag, "--dir", tmp, "--pattern", "*")
        for e in m["files"]:
            dest = data / e["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as out:
                for p in e["parts"]:
                    with open(Path(tmp) / p["asset"], "rb") as f:
                        shutil.copyfileobj(f, out)
            if sha256(dest) != e["sha256"]:
                os.remove(dest)
                raise SystemExit(f"{e['path']}: sha256 mismatch after download")
    print(f"fetched {len(m['files'])} files into {data} (sha256 checked)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pack", "upload", "verify", "fetch"])
    ap.add_argument("--data", help="$DATA of chv/ice/config.sh (pack, fetch)")
    ap.add_argument("--stage", help="directory of the release assets (pack, upload, verify)")
    ap.add_argument("--tag", default=TAG)
    args = ap.parse_args()
    if args.action == "pack":
        pack(Path(args.data), Path(args.stage))
    elif args.action == "upload":
        upload(Path(args.stage), args.tag)
    elif args.action == "verify":
        verify(Path(args.stage), args.tag)
    else:
        fetch(Path(args.data), args.tag)


if __name__ == "__main__":
    main()

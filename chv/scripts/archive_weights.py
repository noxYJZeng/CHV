"""Archive and restore the Stage-1 model weights on the Hugging Face Hub (private repositories).

Weights are not in git. Two repositories hold every model the Stage-1 reports were computed with:
  pi_0      YJZENG/chv-stage1-pi0-qwen3-1.7b      warm-start SFT model (also the SFT writer, actor and scorer)
  writers   YJZENG/chv-stage1-writers-qwen3-1.7b  LoRA adapters on pi_0: the evaluated update of each of the 14
                                                  writer runs (update_100; update_50 for same_question / trajectory),
                                                  with the run's config.json and log.jsonl

  python -m chv.scripts.archive_weights upload --data $DATA          # ICE: upload, then verify
  python -m chv.scripts.archive_weights verify --data $DATA          # remote files == local files == recorded hashes
  python -m chv.scripts.archive_weights fetch  --data $DATA          # download into the $DATA layout the jobs expect

`verify` checks every remote file against the local file (LFS sha256, or bytes for small files) and against every
sha256 recorded in results/**/inputs.sha256 by the evaluation jobs, and writes results/weights_manifest.json
(repository, commit, path, sha256, size). `fetch` checks the downloaded files against that manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

PI0_REPO = "YJZENG/chv-stage1-pi0-qwen3-1.7b"
WRITER_REPO = "YJZENG/chv-stage1-writers-qwen3-1.7b"
WRITERS = {**{f"writer_{m}_s{s}{t}": "update_100" for m in ("chv", "likelihood") for s in (17, 29, 43) for t in ("", "_fixbank")},
           "writer_same_question_s17": "update_50", "writer_trajectory_s17": "update_50"}
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results/weights_manifest.json"

PI0_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
---
# CHV Stage 1: pi_0 (warm-start SFT of Qwen3-1.7B)

Shared warm start of the CHV Stage-1 experiments (CSE 8803, Fall 2026): SEED's SFT trainer on 910 Search-QA
trajectory-skill examples (`results/warmstart/` in the code repository). In Stage 1 it is the actor, the frozen
scorer and the SFT writer. Code, data and reports: github.com/noxYJZeng/CHV, branch `stage1` (`chv/README.md`).
"""

WRITER_CARD = """---
base_model: YJZENG/chv-stage1-pi0-qwen3-1.7b
library_name: peft
---
# CHV Stage 1: writer LoRA adapters

LoRA adapters on pi_0 (`YJZENG/chv-stage1-pi0-qwen3-1.7b`), one folder per writer run, holding the evaluated update
(the one every Stage-1 report used), the run's `config.json` (TrainConfig) and `log.jsonl` (per-update training log).

| Folder | Reward | Bank | Evaluated update |
|---|---|---|---|
| `writer_chv_s{17,29,43}` | CHV (gate-return covariance) | HotpotQA-only train bank (original, audited) | update_100 |
| `writer_likelihood_s{17,29,43}` | source-action likelihood gain | HotpotQA-only train bank (original, audited) | update_100 |
| `writer_{chv,likelihood}_s{17,29,43}_fixbank` | as above | corrected NQ + HotpotQA bank (replication) | update_100 |
| `writer_same_question_s17`, `writer_trajectory_s17` | single-seed diagnostics | original | update_50 |

Code, data and reports: github.com/noxYJZeng/CHV, branch `stage1` (`chv/README.md`, `chv/STAGE1_RESULTS.md`).
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def local_files(data: Path) -> Dict[str, List[Tuple[str, Path]]]:
    """repo -> [(path in repo, local file)]"""
    pi0 = data / "models/qwen3-1.7b-chv-sft"
    out = {PI0_REPO: [(p.name, p) for p in sorted(pi0.iterdir()) if p.is_file()], WRITER_REPO: []}
    for run, upd in WRITERS.items():
        r = data / "chv/runs" / run
        out[WRITER_REPO] += [(f"{run}/{n}", r / n) for n in ("config.json", "log.jsonl")]
        out[WRITER_REPO] += [(f"{run}/{upd}/{p.name}", p) for p in sorted((r / upd).iterdir()) if p.is_file()]
    for files in out.values():
        missing = [str(p) for _, p in files if not p.is_file()]
        if missing:
            raise SystemExit(f"missing local files: {missing}")
    return out


def recorded_hashes() -> Dict[str, set]:
    """sha256 recorded by the evaluation jobs, keyed by the path suffix used in the repositories."""
    rec: Dict[str, set] = {}
    for f in ROOT.glob("results/**/inputs.sha256"):
        for line in f.read_text().splitlines():
            h, _, p = line.strip().partition("  ")
            if "/models/qwen3-1.7b-chv-sft/" in p:
                key = (PI0_REPO, p.rsplit("/", 1)[1])
            elif "/chv/runs/writer_" in p:
                key = (WRITER_REPO, p.split("/chv/runs/", 1)[1])
            else:
                continue
            rec.setdefault(key, set()).add(h)
    return rec


def upload(data: Path) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    for repo, files in local_files(data).items():
        api.create_repo(repo, private=True, exist_ok=True)
        card = PI0_CARD if repo == PI0_REPO else WRITER_CARD
        ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in files]
        ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
        info = api.create_commit(repo, operations=ops, commit_message="CHV Stage 1 weights")
        print(f"uploaded {len(files)} files to {repo} ({info.oid})")


def verify(data: Path) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    rec = recorded_hashes()
    manifest, bad, checked_rec = {}, [], 0
    for repo, files in local_files(data).items():
        if api.repo_info(repo).private is not True:
            bad.append(f"{repo} is not private")
        remote = {f.path: f for f in api.list_repo_tree(repo, recursive=True, expand=True) if hasattr(f, "size")}
        commit = api.repo_info(repo).sha
        entries = []
        for name, p in files:
            h, size = sha256(p), p.stat().st_size
            r = remote.get(name)
            if r is None:
                bad.append(f"{repo}/{name}: not uploaded")
                continue
            if r.size != size or (r.lfs is not None and r.lfs.sha256 != h):
                bad.append(f"{repo}/{name}: remote differs from local")
            if (repo, name) in rec:
                checked_rec += 1
                if rec[repo, name] != {h}:
                    bad.append(f"{repo}/{name}: local sha256 {h[:12]} differs from recorded {sorted(rec[repo, name])}")
            entries.append({"path": name, "sha256": h, "size": size})
        manifest[repo] = {"commit": commit, "private": True, "files": entries}
    missing_rec = [f"{r}/{n}" for r, n in rec if not any(e["path"] == n for e in manifest.get(r, {}).get("files", []))]
    if missing_rec:
        bad.append(f"recorded inputs not archived: {missing_rec}")
    if bad:
        raise SystemExit("VERIFY FAILED\n  " + "\n  ".join(bad))
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    n = sum(len(m["files"]) for m in manifest.values())
    print(f"VERIFIED: {n} files remote == local; {checked_rec} match the hashes recorded by the evaluation jobs; "
          f"wrote {MANIFEST}")


def fetch(data: Path) -> None:
    from huggingface_hub import snapshot_download

    manifest = json.loads(MANIFEST.read_text())
    dest = {PI0_REPO: data / "models/qwen3-1.7b-chv-sft", WRITER_REPO: data / "chv/runs"}
    for repo, m in manifest.items():
        snapshot_download(repo, revision=m["commit"], local_dir=dest[repo], allow_patterns=[e["path"] for e in m["files"]])
        bad = [e["path"] for e in m["files"] if sha256(dest[repo] / e["path"]) != e["sha256"]]
        if bad:
            raise SystemExit(f"{repo}: sha256 mismatch for {bad}")
        print(f"fetched {len(m['files'])} files of {repo} into {dest[repo]} (sha256 checked)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload", "verify", "fetch"])
    ap.add_argument("--data", required=True, help="$DATA of chv/ice/config.sh")
    args = ap.parse_args()
    data = Path(args.data)
    if args.action == "upload":
        upload(data)
        verify(data)
    else:
        {"verify": verify, "fetch": fetch}[args.action](data)


if __name__ == "__main__":
    main()

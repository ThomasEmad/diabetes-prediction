#!/usr/bin/env python3
"""Create (or update) the Hugging Face Space and upload the app.

Usage:
    HF_TOKEN=hf_xxx python scripts/deploy_hf_space.py [--repo-name ckd-prediction]
                                                      [--private] [--dry-run]

Needs a Hugging Face *write* token from the account that should own the Space.
The token is read from the environment or from stdin, never written to disk.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "deploy" / "huggingface"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-name", default="ckd-prediction")
    ap.add_argument("--private", action="store_true", help="create the Space private instead of public")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not BUNDLE.exists():
        print("Bundle missing; run: python scripts/prepare_hf_space.py", file=sys.stderr)
        return 2

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token and not sys.stdin.isatty():
        token = sys.stdin.read().strip()
    if not token and not args.dry_run:
        print("No token: set HF_TOKEN or pipe a write token on stdin.", file=sys.stderr)
        return 2

    if args.dry_run:
        files = sorted(p for p in BUNDLE.rglob("*") if p.is_file())
        print(f"Would upload {len(files)} files ({sum(p.stat().st_size for p in files)/1e6:.1f} MB) "
              f"to space '{args.repo_name}' (private={args.private})")
        for p in files[:8]:
            print("  ", p.relative_to(BUNDLE))
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami()
    owner = who.get("name")
    repo_id = f"{owner}/{args.repo_name}"
    print(f"Signed in as {owner}")

    url = api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="streamlit",
                          private=args.private, exist_ok=True)
    print(f"Space ready: {url}")

    api.upload_folder(folder_path=str(BUNDLE), repo_id=repo_id, repo_type="space",
                      commit_message="CKD prediction app: full analysis pipeline")
    print(f"Uploaded {repo_id}")
    print(f"Live URL: https://huggingface.co/spaces/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

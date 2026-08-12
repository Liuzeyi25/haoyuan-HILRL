#!/usr/bin/env python3
"""Fail when tracked files contain common double-blind identity leaks."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()

CONTENT_RULES = {
    "absolute user path": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"),
    "email address": re.compile(
        r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    ),
    "host metadata": re.compile(r"\b(?:gethostname|platform\.node|HOSTNAME)\b"),
    "unique serial device": re.compile(r"/dev/serial/by-id/[^\s\"']+"),
    "numeric camera serial": re.compile(
        r"serial_number[^\n]{0,32}[\"'][0-9]{6,}[\"']", re.IGNORECASE
    ),
    "private network address": re.compile(
        r"(?:robot_ip|gripper_ip|server_url|https?://)[^\n]{0,24}"
        r"\b(?:10(?:\.[0-9]{1,3}){3}|172\.(?:1[6-9]|2[0-9]|3[01])"
        r"(?:\.[0-9]{1,3}){2}|192\.168(?:\.[0-9]{1,3}){2})\b",
        re.IGNORECASE,
    ),
    "forced online W&B": re.compile(
        r"(?:WANDB_MODE\s*=\s*[\"']?online|mode\s*=\s*[\"']online[\"'])",
        re.IGNORECASE,
    ),
    "W&B source upload": re.compile(r"save_code\s*=\s*True|\.log_code\("),
    "date-coded run identifier": re.compile(
        r"(?:run[_-]?tag|demo_data_subdir|checkpoint_path|demo_path|progress_model_path)"
        r"[^\n]{0,100}(?:20[0-9]{6}|\b[0-9]{4}_[0-9]{4,6}\b)",
        re.IGNORECASE,
    ),
    "embedded private key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
}

RISKY_PATH_RULES = {
    "OS metadata": re.compile(r"(?:^|/)\.DS_Store$"),
    "experiment-local README": re.compile(r"^examples/experiments/.+\.md$", re.I),
    "experiment-local launcher": re.compile(r"^examples/experiments/.+\.sh$", re.I),
    "runtime artifact": re.compile(
        r"(?:^|/)(?:logs?|wandb|diag_batches|mc_returns|tmp|checkpoints?)(?:/|$)",
        re.I,
    ),
    "backup copy": re.compile(
        r"(?:\bcopy\b|(?:^|[_-])(?:bak|backup|origin)(?:[_.-]|$))", re.I
    ),
}


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, errors="replace"
    )


def tracked_files() -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT
    ).decode("utf-8", errors="replace")
    return [path for path in output.split("\0") if path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-git-metadata",
        action="store_true",
        help="Also print remotes and commit authors for manual pre-release review.",
    )
    args = parser.parse_args()

    findings: list[tuple[str, str, int, str]] = []
    for relative_path in tracked_files():
        for label, pattern in RISKY_PATH_RULES.items():
            if pattern.search(relative_path):
                findings.append((label, relative_path, 0, "tracked path"))

        path = ROOT / relative_path
        if path.resolve() == SELF or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in CONTENT_RULES.items():
                if pattern.search(line):
                    findings.append((label, relative_path, line_number, line.strip()))

    if args.show_git_metadata:
        print("Git metadata (manually verify every identity before release):")
        print(git("remote", "-v").strip() or "  <no remotes>")
        authors = sorted(
            {line for line in git("log", "--format=%aN <%aE>").splitlines() if line}
        )
        print("\n".join(authors) or "  <no commits>")
        print()

    if findings:
        print(f"Anonymity audit failed with {len(findings)} finding(s):")
        for label, path, line_number, excerpt in findings:
            location = f"{path}:{line_number}" if line_number else path
            print(f"- [{label}] {location}: {excerpt}")
        return 1

    print(f"Tracked-source anonymity audit passed for {len(tracked_files())} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

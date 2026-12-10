"""
Freeze the sample: validate the already-fetched sample_human_filtered.csv /
sample_agent_filtered.csv against the bugs and construct-validity gap the two
independent audits found, apply exclusions (no top-up -- we accept a smaller
final human count), and update pr_files_dataset.csv + data/ to match.

Exclusions applied:
  1. Known bot-login gap: pytorchbot (regex requires a -/_ delimiter before
     "bot"; "pytorchbot" has none). Added to KNOWN_BOT_LOGINS in
     fetch_github_pool.py for future runs; excluded by hand here since we are
     not re-scanning.
  2. AI-disclosure contamination: scan every human-sample PR's title, body,
     AND every commit message (not just the PR body, which is what the first
     audit's lower-bound scan covered) for AI-authorship disclosure signals.
     A human account opening a PR containing agent-written code is invisible
     to any identity-based bot filter -- this has to be caught from content.
  3. File-list truncation: re-check (both groups) whether a PR's raw changed-
     file list hit the 300-file pagination cap (fetch_pr_files's `truncated`
     flag) -- if so, qualifying_files may be incomplete, so exclude rather
     than silently under-report.

Run: python3 finalize_sample.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

import fetch_github_pool as m

HUMAN_CSV = "sample_human_filtered.csv"
AGENT_CSV = "sample_agent_filtered.csv"
FILES_CSV = "pr_files_dataset.csv"
DATA_DIR = Path("data")

PYTORCHBOT_LOGIN = "pytorchbot"

# Broader than the first audit's literal "Agent details" template match --
# covers co-author trailers, "generated/written by <tool>" phrasing, explicit
# AI-generated/AI-assisted labels, and the common emoji marker.
#
# Deliberately does NOT match bare "anthropic"/"openai" company-domain names:
# a human co-author with an @anthropic.com or @openai.com email (an employee
# of that company) is a real false-positive mode -- confirmed in practice on
# anthropics/claude-plugins-official#7177 ("Co-authored-by: mhegazy
# <mhegazy@anthropic.com>", a human self-co-author, not AI disclosure). Match
# the actual tool/agent NAME instead, which is what genuine disclosure uses
# (e.g. vllm-project/vllm#71833: "Co-authored-by: Codex <codex@openai.com>").
AI_DISCLOSURE_PATTERN = re.compile(
    r"(?i)co-authored-by:[^\n]*(claude|copilot|\bcodex\b|devin[ -]?ai|devin-ai-integration|chatgpt|gpt-4)"
    r"|generated[ -](with|by)[ -](claude|copilot|codex|devin|cursor|chatgpt|an ai|ai)\b"
    r"|written[ -]by[ -](claude|copilot|codex|devin|cursor|chatgpt|an ai)\b"
    r"|\bai[ -]generated\b|\bai[ -]assisted\b|\bagent details\b"
    r"|\U0001F916"  # robot emoji
)


def fetch_pr_commit_messages(repo_full, number):
    owner, name = repo_full.split("/", 1)
    messages = []
    for page in range(1, 4):
        r = m.gh_get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{number}/commits",
            params={"per_page": 100, "page": page},
        )
        if r is None:
            break
        batch = r.json()
        if not batch:
            break
        messages.extend(c["commit"]["message"] for c in batch)
        if len(batch) < 100:
            break
    return messages


def scan_disclosure(repo_full, number):
    owner, name = repo_full.split("/", 1)
    pr_r = m.gh_get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}")
    if pr_r is None:
        return None
    pr = pr_r.json()
    text_blobs = [("title", pr.get("title") or ""), ("body", pr.get("body") or "")]
    for msg in fetch_pr_commit_messages(repo_full, number):
        text_blobs.append(("commit_message", msg))
    for source, text in text_blobs:
        match = AI_DISCLOSURE_PATTERN.search(text)
        if match:
            return source, match.group(0)
    return None


def check_truncation(repo_full, number):
    pr, files, truncated = m.fetch_pr_files(repo_full, number)
    return truncated


def main():
    human = pd.read_csv(HUMAN_CSV)
    agent = pd.read_csv(AGENT_CSV)
    print(f"Starting: {len(human)} human, {len(agent)} agent rows")

    exclusions = []  # (group, repo, number, reason, detail)

    # 1. pytorchbot
    pb_rows = human[human.user == PYTORCHBOT_LOGIN]
    for _, row in pb_rows.iterrows():
        exclusions.append(("human", row.repo, row.number, "bot_login_gap", "pytorchbot"))

    # 2. AI-disclosure scan over the whole human sample (title+body+commits)
    print("Scanning human sample for AI-disclosure signals (title/body/commits)...")
    for i, row in enumerate(human.itertuples(), 1):
        if any(e[1] == row.repo and e[2] == row.number for e in exclusions):
            continue  # already excluded as pytorchbot, skip re-scanning
        result = scan_disclosure(row.repo, row.number)
        if result:
            source, snippet = result
            exclusions.append(("human", row.repo, row.number, f"ai_disclosure:{source}", snippet[:120]))
            print(f"  FLAGGED {row.repo}#{row.number} ({row.user}) via {source}: {snippet[:120]!r}")
        if i % 50 == 0:
            print(f"  {i}/{len(human)} scanned")

    # 3. File-list truncation check, both groups
    print("Checking for 300-file truncation (human)...")
    for i, row in enumerate(human.itertuples(), 1):
        if any(e[1] == row.repo and e[2] == row.number for e in exclusions):
            continue
        if check_truncation(row.repo, row.number):
            exclusions.append(("human", row.repo, row.number, "files_truncated", ">=300 raw files"))
            print(f"  TRUNCATED {row.repo}#{row.number}")
        if i % 50 == 0:
            print(f"  {i}/{len(human)} checked")

    print("Checking for 300-file truncation (agent)...")
    for i, row in enumerate(agent.itertuples(), 1):
        if check_truncation(row.repo, row.number):
            exclusions.append(("agent", row.repo, row.number, "files_truncated", ">=300 raw files"))
            print(f"  TRUNCATED {row.repo}#{row.number}")
        if i % 50 == 0:
            print(f"  {i}/{len(agent)} checked")

    excl_df = pd.DataFrame(exclusions, columns=["group", "repo", "number", "reason", "detail"])
    excl_df.to_csv("exclusions.csv", index=False)
    print(f"\n{len(excl_df)} total exclusions -> exclusions.csv")
    print(excl_df.groupby(["group", "reason"]).size().to_string())

    human_excl_keys = set(zip(excl_df[excl_df.group == "human"].repo, excl_df[excl_df.group == "human"].number))
    agent_excl_keys = set(zip(excl_df[excl_df.group == "agent"].repo, excl_df[excl_df.group == "agent"].number))

    human_final = human[~human.apply(lambda r: (r.repo, r.number) in human_excl_keys, axis=1)]
    agent_final = agent[~agent.apply(lambda r: (r.repo, r.number) in agent_excl_keys, axis=1)]

    human_final.to_csv(HUMAN_CSV, index=False)
    agent_final.to_csv(AGENT_CSV, index=False)
    print(f"\nFinal: {len(human_final)} human (was {len(human)}), {len(agent_final)} agent (was {len(agent)})")

    # Trim pr_files_dataset.csv and delete orphaned files on disk
    files_df = pd.read_csv(FILES_CSV)
    all_excl_keys = human_excl_keys | agent_excl_keys
    is_excluded = files_df.apply(lambda r: (r.repo, r.pr_number) in all_excl_keys, axis=1)
    orphaned = files_df[is_excluded]
    for _, row in orphaned.iterrows():
        for p in (row.local_before_path, row.local_after_path):
            path = Path(p)
            if path.exists():
                path.unlink()
    files_final = files_df[~is_excluded]
    files_final.to_csv(FILES_CSV, index=False)
    print(f"pr_files_dataset.csv: {len(files_final)} rows (removed {len(orphaned)} from excluded PRs)")

    print("\nFinal agent per-agent breakdown:")
    print(agent_final.groupby("agent").size().to_string())


if __name__ == "__main__":
    main()

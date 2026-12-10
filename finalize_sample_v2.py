"""
Round 2 of sample finalization, after an independent re-check of the
round-1 exclusions found two problems in finalize_sample.py's
AI_DISCLOSURE_PATTERN / scan_disclosure:

  1. False positives (14 PRs, all in MervinPraison/PraisonAI and
     homeassistant-ai/ha-mcp): the literal "ai-generated" match was firing on
     CodeRabbit's own auto-appended review-bot HTML comment marker
     (`<!-- coderabbit-ai-generated:v1 -->`) -- "ai" there means CodeRabbit is
     an AI *reviewer*, not that the PR's code is AI-written. Verified live:
     all 14 bodies contain that exact marker and nothing else that matches any
     disclosure signal. Restoring these 14 to the human pool.
  2. False negatives (real contamination the text regex missed, found via a
     25-PR random spot check of the "clean" 170): phrasings like "I used
     OpenAI Codex for implementation", "<tool> assisted with", "Made with
     <tool>" weren't covered; and a case where a PR's *commits* are literally
     authored by `copilot-swe-agent[bot]` (per GitHub's own commit `author`
     field) but the commit *message* text only names the human as co-author --
     invisible to any text-only regex.

This script: restores the 14 (re-fetching their file-filter row + before/after
content, since those were deleted by round 1), re-scans ALL 184 candidates
(170 round-1 survivors + 14 restored) with an improved detector (HTML-comment
stripping + widened phrasing + structural commit-author bot check), and
produces the new final sample_human_filtered.csv / pr_files_dataset.csv / data/.

Run: python3 finalize_sample_v2.py
"""
import re
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

import fetch_github_pool as m
import finalize_sample as f1  # reuse fetch_pr_commit_messages

HUMAN_CSV = "sample_human_filtered.csv"
FILES_CSV = "pr_files_dataset.csv"
DATA_DIR = Path("data")

RESTORE_CANDIDATES = [
    ("MervinPraison/PraisonAI", 6970), ("MervinPraison/PraisonAI", 7001),
    ("MervinPraison/PraisonAI", 6959), ("MervinPraison/PraisonAI", 6985),
    ("MervinPraison/PraisonAI", 6978), ("MervinPraison/PraisonAI", 6956),
    ("MervinPraison/PraisonAI", 6967), ("MervinPraison/PraisonAI", 6969),
    ("MervinPraison/PraisonAI", 7031), ("MervinPraison/PraisonAI", 7010),
    ("homeassistant-ai/ha-mcp", 3202), ("homeassistant-ai/ha-mcp", 3159),
    ("homeassistant-ai/ha-mcp", 3188), ("homeassistant-ai/ha-mcp", 3254),
]

HTML_COMMENT = re.compile(r"<!--[\s\S]*?-->")


def strip_html_comments(text):
    return HTML_COMMENT.sub(" ", text)


# v2: HTML comments stripped before matching (fixes the CodeRabbit collision --
# genuine self-disclosure is written as visible prose, not hidden bot metadata).
# Widened: "made with <tool>", "i used <tool>", "<tool> ... assisted/implemented/
# investigated/wrote/drafted". Bare "claude"/"cursor" (real human name / generic
# word, per the audit) are only matched inside these qualified phrase contexts,
# never standalone.
AI_DISCLOSURE_PATTERN_V2 = re.compile(
    r"(?i)co-authored-by:[^\n]*(claude|copilot|\bcodex\b|devin[ -]?ai|devin-ai-integration|chatgpt|gpt-4)"
    r"|generated[ -](with|by)[ -](claude|copilot|codex|devin|cursor|chatgpt|an ai|ai)\b"
    r"|written[ -]by[ -](claude|copilot|codex|devin|cursor|chatgpt|an ai)\b"
    r"|made[ -]with[ :]*\[?(claude|copilot|codex|devin|cursor|chatgpt)\b"
    r"|\bi used (openai codex|claude|copilot|cursor|devin ai|chatgpt)\b"
    r"|(openai codex|claude code|github copilot|devin ai|\bcursor\b)[^.\n]{0,60}"
    r"\b(assist|implement|investigat|wrote|generat|creat|draft)"
    r"|\bai[ -]generated\b|\bai[ -]assisted\b|\bagent details\b"
    r"|\U0001F916"  # robot emoji
)


def scan_disclosure_v2(repo_full, number):
    owner, name = repo_full.split("/", 1)
    pr_r = m.gh_get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}")
    if pr_r is None:
        return None
    pr = pr_r.json()
    text_blobs = [
        ("title", pr.get("title") or ""),
        ("body", strip_html_comments(pr.get("body") or "")),
    ]
    for msg in f1.fetch_pr_commit_messages(repo_full, number):
        text_blobs.append(("commit_message", msg))
    for source, text in text_blobs:
        match = AI_DISCLOSURE_PATTERN_V2.search(text)
        if match:
            return source, match.group(0)
    return None


def fetch_commit_author_logins(repo_full, number):
    """(login, type) for each commit's GitHub-linked author -- catches bot-
    authored commits (e.g. copilot-swe-agent[bot]) whose message text credits
    only a human co-author, invisible to text regex alone."""
    owner, name = repo_full.split("/", 1)
    out = []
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
        for c in batch:
            author = c.get("author") or {}
            out.append((author.get("login"), author.get("type")))
        if len(batch) < 100:
            break
    return out


# NOT the generic is_bot_login() -- that also catches CI/automation bots
# unrelated to AI code generation (confirmed in practice: pre-commit-ci[bot]
# just runs deterministic formatters; tests-posthog[bot] is PostHog's own
# test-runner). We specifically want commits authored by a known AI-CODING
# agent account (type=="Bot" AND login names one of the 6 agents), e.g.
# Alfanous-team/alfanous#621's commits literally authored by "Copilot"
# (type="Bot", message "Initial plan" -- Copilot's standard opening commit).
CODING_AGENT_BOT_PATTERN = re.compile(r"(?i)copilot|codex|claude|devin|cursor|jules")


def is_coding_agent_bot(login, user_type):
    if user_type != "Bot" or not login:
        return False
    return bool(CODING_AGENT_BOT_PATTERN.search(login))


def check_bot_authored_commit(repo_full, number):
    for login, utype in fetch_commit_author_logins(repo_full, number):
        if is_coding_agent_bot(login, utype):
            return login
    return None


def rebuild_row(repo_full, number):
    """Re-derive a full sample_human_filtered.csv row for a restored PR
    (its file-filter data was discarded in round 1)."""
    pr_r = m.gh_get(f"https://api.github.com/repos/{repo_full.split('/')[0]}/{repo_full.split('/')[1]}/pulls/{number}")
    pr, files, truncated = m.fetch_pr_files(repo_full, number)
    if pr is None or truncated:
        return None
    qual = m.qualifying_py_files(files)
    if not qual:
        return None
    merge_base_sha = m.get_merge_base_sha(repo_full, pr["base"]["sha"], pr["head"]["sha"])
    if merge_base_sha is None:
        return None
    return {
        "repo": repo_full, "number": number, "agent": "human",
        "user": pr["user"]["login"], "merged": pr.get("merged_at") is not None,
        "base_sha": pr["base"]["sha"], "head_sha": pr["head"]["sha"],
        "merge_base_sha": merge_base_sha,
        "n_qualifying_py_files": len(qual), "qualifying_files": ";".join(qual),
    }


def raw_url(owner, name, sha, path):
    encoded_path = "/".join(quote(seg) for seg in path.split("/"))
    return f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/{encoded_path}"


FETCH_SESSION = requests.Session()
FETCH_SESSION.headers.update({"User-Agent": "aidev-security-study"})


def fetch_raw(url, max_retries=3):
    for _ in range(max_retries):
        try:
            r = FETCH_SESSION.get(url, timeout=30)
        except requests.RequestException:
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code == 404:
            return None
    return None


def fetch_files_for_row(row):
    owner, name = row["repo"].split("/", 1)
    out_rows = []
    for path in row["qualifying_files"].split(";"):
        before = fetch_raw(raw_url(owner, name, row["merge_base_sha"], path))
        after = fetch_raw(raw_url(owner, name, row["head_sha"], path))
        if before is None or after is None:
            continue
        pr_dir = DATA_DIR / row["agent"] / f"{owner}__{name}" / str(row["number"])
        before_path = pr_dir / "before" / path
        after_path = pr_dir / "after" / path
        before_path.parent.mkdir(parents=True, exist_ok=True)
        after_path.parent.mkdir(parents=True, exist_ok=True)
        before_path.write_bytes(before)
        after_path.write_bytes(after)
        out_rows.append({
            "group": "human", "agent": "human", "repo": row["repo"], "pr_number": row["number"],
            "user": row["user"], "merged": row["merged"], "file_path": path,
            "merge_base_sha": row["merge_base_sha"], "head_sha": row["head_sha"],
            "github_before_url": f'https://github.com/{owner}/{name}/blob/{row["merge_base_sha"]}/{path}',
            "github_after_url": f'https://github.com/{owner}/{name}/blob/{row["head_sha"]}/{path}',
            "pr_url": f'https://github.com/{owner}/{name}/pull/{row["number"]}',
            "local_before_path": str(before_path), "local_after_path": str(after_path),
        })
    return out_rows


def main():
    human = pd.read_csv(HUMAN_CSV)
    print(f"Starting round 2: {len(human)} human rows (round-1 survivors)")

    print(f"Restoring {len(RESTORE_CANDIDATES)} CodeRabbit-false-positive PRs...")
    restored_rows = []
    for repo, num in RESTORE_CANDIDATES:
        row = rebuild_row(repo, num)
        if row is None:
            print(f"  WARNING: could not rebuild {repo}#{num}, skipping restore")
            continue
        restored_rows.append(row)
    print(f"  Rebuilt {len(restored_rows)}/{len(RESTORE_CANDIDATES)} rows")

    candidates = pd.concat([human, pd.DataFrame(restored_rows)], ignore_index=True)
    print(f"Candidate pool for v2 re-scan: {len(candidates)}")

    v2_exclusions = []
    print("Re-scanning all candidates with widened text regex (HTML comments stripped)...")
    for i, row in enumerate(candidates.itertuples(), 1):
        result = scan_disclosure_v2(row.repo, row.number)
        if result:
            source, snippet = result
            v2_exclusions.append((row.repo, row.number, f"ai_disclosure_v2:{source}", snippet[:120]))
            print(f"  FLAGGED {row.repo}#{row.number} ({row.user}) via {source}: {snippet[:120]!r}")
        if i % 50 == 0:
            print(f"  {i}/{len(candidates)} text-scanned")

    print("Checking commit author/committer fields for bot-authored commits...")
    for i, row in enumerate(candidates.itertuples(), 1):
        if any(e[0] == row.repo and e[1] == row.number for e in v2_exclusions):
            continue
        bot_login = check_bot_authored_commit(row.repo, row.number)
        if bot_login:
            v2_exclusions.append((row.repo, row.number, "bot_authored_commit", bot_login))
            print(f"  FLAGGED {row.repo}#{row.number} ({row.user}): commit authored by {bot_login}")
        if i % 50 == 0:
            print(f"  {i}/{len(candidates)} commit-author-checked")

    v2_excl_df = pd.DataFrame(v2_exclusions, columns=["repo", "number", "reason", "detail"])
    v2_excl_df.to_csv("exclusions_v2.csv", index=False)
    print(f"\n{len(v2_excl_df)} new v2 exclusions -> exclusions_v2.csv")
    if len(v2_excl_df):
        print(v2_excl_df.groupby("reason").size().to_string())

    v2_excl_keys = set(zip(v2_excl_df.repo, v2_excl_df.number))
    final = candidates[~candidates.apply(lambda r: (r.repo, r.number) in v2_excl_keys, axis=1)]
    final = final.drop_duplicates(subset=["repo", "number"])
    final.to_csv(HUMAN_CSV, index=False)
    print(f"\nFinal human sample: {len(final)} (was {len(human)} round-1 survivors + "
          f"{len(restored_rows)} restored - {len(v2_excl_df)} new v2 exclusions)")

    # pr_files_dataset.csv: drop newly-excluded rows (+ delete their files),
    # add file rows for restored-and-kept PRs
    files_df = pd.read_csv(FILES_CSV)
    is_newly_excluded = files_df.apply(lambda r: (r.repo, r.pr_number) in v2_excl_keys, axis=1)
    orphaned = files_df[is_newly_excluded]
    for _, row in orphaned.iterrows():
        for p in (row.local_before_path, row.local_after_path):
            path = Path(p)
            if path.exists():
                path.unlink()
    files_df = files_df[~is_newly_excluded]

    restored_kept = [r for r in restored_rows if (r["repo"], r["number"]) not in v2_excl_keys]
    print(f"Fetching before/after content for {len(restored_kept)} restored-and-kept PRs...")
    new_file_rows = []
    for row in restored_kept:
        new_file_rows.extend(fetch_files_for_row(row))
    files_final = pd.concat([files_df, pd.DataFrame(new_file_rows)], ignore_index=True)
    files_final.to_csv(FILES_CSV, index=False)
    print(f"pr_files_dataset.csv: {len(files_final)} rows "
          f"(removed {len(orphaned)}, added {len(new_file_rows)})")


if __name__ == "__main__":
    main()

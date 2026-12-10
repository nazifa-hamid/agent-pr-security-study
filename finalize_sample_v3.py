"""
Round 4: fixes from a fourth independent audit (tasked specifically with
checking whether earlier "false positive" restores were correct, and sampling
all three groups for misclassification -- not just re-checking named examples).

Found:
  1. 2 of round 3's restores were WRONGLY cleared: MervinPraison/PraisonAI
     #6991 and #6971 each have a real disclosure sentence elsewhere in the
     body, separate from the CodeRabbit-footer match that got them restored
     (the reviewer stopped looking once the footer explained the ORIGINAL
     match, missing an unrelated second signal in the same text). Moving
     these to the disclosed group.
  2. 2 more confirmed misses in the "clean" 179, from repo-mandated
     disclosure checkboxes the pattern never covered: vllm-project/vllm#71736
     ("- [x] AI assistance was used during the creation of this PR") and
     pandas-dev/pandas#72523 ("I used AI to develop this pull request" +
     explicit prose). Moving to disclosed group; widening the pattern so a
     full re-scan catches siblings.
  3. A structural signal never checked at all: OpenAI Codex's auto-branch-
     naming convention (`codex/<slug>`, also used by Claude/Devin/Cursor/
     Jules/Copilot web UIs) is invisible to title/body/commit-message text
     but visible in `pulls.head.ref`. Added as a check; 7 candidates flagged
     for re-scan, strongest at 567-labs/instructor (3 PRs, same author).
  4. marin-community/marin (14 PRs in the clean sample) has a deliberate,
     written house policy of STRIPPING AI-attribution language from PR
     titles/bodies before publishing ("Deslop" commits authored by their own
     internal AI-orchestration bot `loom` -- confirmed on 8/11 checked PRs
     across 5 different authors, not an isolated case). For this repo,
     absence of disclosure text is not evidence of a clean PR -- it's the
     policy working as designed. No text-based fix can close this; the only
     sound response is to stop treating this repo's "no match" as "clean."
     Excluding all 14 marin PRs from the clean group entirely (not moved to
     disclosed -- we don't have PR-specific evidence for which ones involved
     AI, just that the repo's signal is unreliable in both directions).

Run: python3 finalize_sample_v3.py
"""
import re

import pandas as pd

import fetch_github_pool as m
import finalize_sample as f1
import finalize_sample_v2 as f2

HUMAN_CSV = "sample_human_filtered.csv"
DISCLOSED_CSV = "sample_human_disclosed.csv"
FILES_CSV = "pr_files_dataset.csv"

CONFIRMED_MISCLASSIFIED = [
    ("MervinPraison/PraisonAI", 6991),
    ("MervinPraison/PraisonAI", 6971),
    ("vllm-project/vllm", 71736),
    ("pandas-dev/pandas", 72523),
]

MARIN_EXCLUDE_REPO = "marin-community/marin"

BRANCH_PREFIX_PATTERN = re.compile(r"^(codex|claude|devin|cursor|jules|copilot)/", re.IGNORECASE)

# v3: adds the repo-mandated checkbox phrasings found by reading pandas's and
# vllm's actual PR templates (confirmed real policies, not edge cases).
AI_DISCLOSURE_PATTERN_V3 = re.compile(
    f2.AI_DISCLOSURE_PATTERN_V2.pattern
    + r"|ai assistance was used during the creation of this pr"
    + r"|i used ai to develop this pull request",
    re.IGNORECASE,
)


def scan_disclosure_v3(repo_full, number):
    owner, name = repo_full.split("/", 1)
    pr_r = m.gh_get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}")
    if pr_r is None:
        return None
    pr = pr_r.json()

    branch = (pr.get("head") or {}).get("ref") or ""
    if BRANCH_PREFIX_PATTERN.match(branch):
        return "branch_name", branch

    text_blobs = [
        ("title", pr.get("title") or ""),
        ("body", f2.strip_html_comments(pr.get("body") or "")),
    ]
    for msg in f1.fetch_pr_commit_messages(repo_full, number):
        text_blobs.append(("commit_message", msg))
    for source, text in text_blobs:
        match = AI_DISCLOSURE_PATTERN_V3.search(text)
        if match:
            return source, match.group(0)
    return None


def main():
    human = pd.read_csv(HUMAN_CSV)
    disclosed = pd.read_csv(DISCLOSED_CSV)
    print(f"Starting round 4: {len(human)} clean, {len(disclosed)} disclosed")

    # 1. Move the 4 confirmed misclassified PRs to disclosed
    moved_keys = set(CONFIRMED_MISCLASSIFIED)
    to_move = human[human.apply(lambda r: (r.repo, r.number) in moved_keys, axis=1)].copy()
    to_move["agent"] = "human_disclosed_ai"
    print(f"Moving {len(to_move)} confirmed-misclassified PRs to disclosed group")

    # 2. Exclude all marin-community/marin PRs from clean (not moved -- no
    # PR-specific evidence per-row, just repo-wide signal unreliability)
    marin_mask = human.repo == MARIN_EXCLUDE_REPO
    print(f"Excluding {marin_mask.sum()} marin-community/marin PRs (policy makes signal unreliable)")

    remaining = human[~human.apply(lambda r: (r.repo, r.number) in moved_keys, axis=1) & ~marin_mask].copy()
    print(f"Remaining to re-scan with v3 detector: {len(remaining)}")

    v3_hits = []
    for i, row in enumerate(remaining.itertuples(), 1):
        result = scan_disclosure_v3(row.repo, row.number)
        if result:
            source, detail = result
            v3_hits.append((row.repo, row.number, source, detail))
            print(f"  FLAGGED {row.repo}#{row.number} ({row.user}) via {source}: {str(detail)[:100]!r}")
        if i % 25 == 0:
            print(f"  {i}/{len(remaining)} rescanned")

    v3_hits_df = pd.DataFrame(v3_hits, columns=["repo", "number", "source", "detail"])
    v3_hits_df.to_csv("exclusions_v3.csv", index=False)
    print(f"\n{len(v3_hits_df)} new v3 hits -> exclusions_v3.csv")

    v3_keys = set(zip(v3_hits_df.repo, v3_hits_df.number))
    v3_moved = remaining[remaining.apply(lambda r: (r.repo, r.number) in v3_keys, axis=1)].copy()
    v3_moved["agent"] = "human_disclosed_ai"

    final_clean = remaining[~remaining.apply(lambda r: (r.repo, r.number) in v3_keys, axis=1)]
    final_disclosed = pd.concat([disclosed, to_move, v3_moved], ignore_index=True).drop_duplicates(subset=["repo", "number"])

    final_clean.to_csv(HUMAN_CSV, index=False)
    final_disclosed.to_csv(DISCLOSED_CSV, index=False)
    print(f"\nFinal: clean={len(final_clean)} (was {len(human)}), "
          f"disclosed={len(final_disclosed)} (was {len(disclosed)})")

    # pr_files_dataset.csv: relabel moved rows' group/agent, drop marin-excluded rows
    files = pd.read_csv(FILES_CSV)
    moved_and_v3_keys = moved_keys | v3_keys
    is_moved = files.apply(lambda r: (r.repo, r.pr_number) in moved_and_v3_keys, axis=1)
    files.loc[is_moved, "group"] = "human_disclosed"
    files.loc[is_moved, "agent"] = "human_disclosed_ai"
    is_marin = (files.repo == MARIN_EXCLUDE_REPO) & (files.group == "human")
    print(f"Dropping {is_marin.sum()} marin file-rows from pr_files_dataset.csv")
    files_final = files[~is_marin]
    files_final.to_csv(FILES_CSV, index=False)
    print(f"pr_files_dataset.csv: {len(files_final)} rows")


if __name__ == "__main__":
    main()

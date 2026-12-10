"""
Correct version of the AIDev-blind-spot test (the original "10/10 absent from
AIDev's table" framing was wrong -- 114/115 disclosed PRs were created after
AIDev's March 31, 2026 collection cutoff, so absence from the table just means
"too recent to be collected," not "detection missed it." That test never
exercised AIDev's detection at all.

Correct test: apply AIDev's presumed detection rules directly to the content
of the 115 disclosed PRs themselves (branch name, author identity, commit
messages) and see what fraction *any* of those rules would actually catch.
Whatever's left uncaught is the real recall gap.

Rules (as specified):
  1. head branch starts with codex/, copilot/, or cursor/
  2. PR author is devin-ai-integration[bot]
  3. any commit message contains "Co-Authored-By: Claude"

Run: python3 test_aidev_detection_recall.py
"""
import re

import pandas as pd

import fetch_github_pool as m
import finalize_sample as f1

BRANCH_RULE = re.compile(r"^(codex|copilot|cursor)/", re.IGNORECASE)
CLAUDE_COAUTHOR_RULE = re.compile(r"co-authored-by:\s*claude", re.IGNORECASE)
DEVIN_BOT_LOGIN = "devin-ai-integration[bot]"


def check_pr(repo_full, number, author):
    owner, name = repo_full.split("/", 1)
    r = m.gh_get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}")
    if r is None:
        return {"rule_branch": None, "rule_devin_bot": None, "rule_claude_commit": None, "branch": None}
    pr = r.json()
    branch = (pr.get("head") or {}).get("ref") or ""

    rule_branch = bool(BRANCH_RULE.match(branch))
    rule_devin_bot = (author == DEVIN_BOT_LOGIN)

    rule_claude_commit = False
    for msg in f1.fetch_pr_commit_messages(repo_full, number):
        if CLAUDE_COAUTHOR_RULE.search(msg):
            rule_claude_commit = True
            break

    return {"rule_branch": rule_branch, "rule_devin_bot": rule_devin_bot,
            "rule_claude_commit": rule_claude_commit, "branch": branch}


def main():
    disc = pd.read_csv("sample_human_disclosed.csv")
    print(f"Testing AIDev-style detection rules against {len(disc)} disclosed PRs...")

    results = []
    for i, row in enumerate(disc.itertuples(), 1):
        res = check_pr(row.repo, row.number, row.user)
        caught = bool(res["rule_branch"] or res["rule_devin_bot"] or res["rule_claude_commit"])
        results.append({"repo": row.repo, "number": row.number, "user": row.user,
                         **res, "caught_by_any_rule": caught})
        if i % 20 == 0:
            print(f"  {i}/{len(disc)} checked")

    df = pd.DataFrame(results)
    df.to_csv("aidev_detection_recall.csv", index=False)

    n = len(df)
    caught = df["caught_by_any_rule"].sum()
    print(f"\n--- Results ---")
    print(f"n = {n}")
    print(f"Caught by branch-name rule (codex/copilot/cursor):  {df['rule_branch'].sum()}")
    print(f"Caught by devin-ai-integration[bot] author rule:    {df['rule_devin_bot'].sum()}")
    print(f"Caught by Co-Authored-By: Claude commit rule:       {df['rule_claude_commit'].sum()}")
    print(f"Caught by ANY rule:                                 {caught} / {n} ({caught/n:.1%})")
    print(f"NOT caught by any rule (real blind spot):           {n-caught} / {n} ({(n-caught)/n:.1%})")

    print("\nUncaught PRs (the real recall gap):")
    print(df[~df.caught_by_any_rule][["repo", "number", "user"]].to_string())


if __name__ == "__main__":
    main()

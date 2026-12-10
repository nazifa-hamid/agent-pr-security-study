"""
Step 7, for real: run Bandit + pinned Semgrep (vendor/p_python_resolved.yaml)
on every PR across all three groups (agent/human_clean/human_disclosed),
before and after, and compute NEW findings (in after, not in before, matched
on rule id + flagged line text -- not line number).

Checkpointed: writes scan_results.csv incrementally and skips PRs already
present on disk if rerun, so a crash/timeout doesn't lose progress.

Run: python3 run_full_scan.py
"""
import json
import re
import subprocess

import pandas as pd

OUT_CSV = "scan_results.csv"


def run_bandit(path):
    try:
        out = subprocess.run(
            ["bandit", "-r", "-f", "json", "-q", path],
            capture_output=True, text=True, timeout=90,
        )
        data = json.loads(out.stdout)
    except Exception as e:
        return None, str(e)
    findings = set()
    for r in data.get("results", []):
        code = r.get("code", "")
        line_no = r.get("line_number")
        flagged_line = ""
        for line in code.splitlines():
            m = re.match(r"^\s*(\d+)\s+(.*)$", line)
            if m and int(m.group(1)) == line_no:
                flagged_line = m.group(2).strip()
                break
        findings.add((r["test_id"], flagged_line))
    return findings, None


def run_semgrep(path):
    try:
        out = subprocess.run(
            ["semgrep", "--config", "vendor/p_python_resolved.yaml", "--metrics=off",
             "-q", "--json", path],
            capture_output=True, text=True, timeout=150,
        )
        data = json.loads(out.stdout)
    except Exception as e:
        return None, str(e)
    findings = set()
    for r in data.get("results", []):
        # extra.lines is a placeholder ("requires login") on Semgrep CE without
        # a logged-in session -- NOT the matched source text. Read the real
        # start line ourselves instead of trusting it, mirroring how Bandit
        # findings are matched (single line, whitespace-normalized).
        line = read_line(r["path"], r["start"]["line"])
        findings.add((r["check_id"], line))
    return findings, None


def read_line(path, line_no):
    try:
        with open(path, errors="replace") as f:
            all_lines = f.readlines()
    except OSError:
        return ""
    if 1 <= line_no <= len(all_lines):
        return " ".join(all_lines[line_no - 1].split())
    return ""


def scan_pr(pr_dir):
    row = {}
    for tool, runner in [("bandit", run_bandit), ("semgrep", run_semgrep)]:
        before, err_b = runner(f"{pr_dir}/before")
        after, err_a = runner(f"{pr_dir}/after")
        if err_b or err_a:
            row[f"{tool}_error"] = err_b or err_a
            row[f"{tool}_new_count"] = None
        else:
            row[f"{tool}_new_count"] = len(after - before)
            row[f"{tool}_error"] = None
    return row


def main():
    a = pd.read_csv("sample_agent_filtered.csv")
    h = pd.read_csv("sample_human_filtered.csv")
    d = pd.read_csv("sample_human_disclosed.csv")

    all_rows = []
    for label, df in [("agent", a), ("human_clean", h), ("human_disclosed", d)]:
        for _, row in df.iterrows():
            owner, name = row.repo.split("/")
            pr_dir = f"data/{row.agent}/{owner}__{name}/{row.number}"
            all_rows.append({"group": label, "repo": row.repo, "number": row.number,
                              "pr_agent": row.agent, "pr_dir": pr_dir})

    try:
        done = pd.read_csv(OUT_CSV)
        done_keys = set(zip(done.repo, done.number))
        results = done.to_dict("records")
        print(f"Resuming: {len(done)} PRs already scanned")
    except FileNotFoundError:
        done_keys = set()
        results = []

    todo = [r for r in all_rows if (r["repo"], r["number"]) not in done_keys]
    print(f"{len(todo)} PRs to scan ({len(all_rows)} total)")

    for i, r in enumerate(todo, 1):
        scan = scan_pr(r["pr_dir"])
        results.append({**r, **scan})
        if i % 10 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {r['group']} {r['repo']}#{r['number']}: "
                  f"bandit_new={scan.get('bandit_new_count')} semgrep_new={scan.get('semgrep_new_count')}")
        if i % 25 == 0:
            pd.DataFrame(results).to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(results)
    df.to_csv(OUT_CSV, index=False)

    df["bandit_flagged"] = df["bandit_new_count"].fillna(0) > 0
    df["semgrep_flagged"] = df["semgrep_new_count"].fillna(0) > 0
    df["and_flagged"] = df["bandit_flagged"] & df["semgrep_flagged"]
    df["or_flagged"] = df["bandit_flagged"] | df["semgrep_flagged"]

    print("\n--- Full scan results ---")
    print(f"n = {len(df)}")
    print(f"Bandit flagged:  {df['bandit_flagged'].sum()} / {len(df)} ({df['bandit_flagged'].mean():.1%})")
    print(f"Semgrep flagged: {df['semgrep_flagged'].sum()} / {len(df)} ({df['semgrep_flagged'].mean():.1%})")
    print(f"AND (both):      {df['and_flagged'].sum()} / {len(df)} ({df['and_flagged'].mean():.1%})")
    print(f"OR (either):     {df['or_flagged'].sum()} / {len(df)} ({df['or_flagged'].mean():.1%})")
    print()
    print("By group:")
    print(df.groupby("group")[["bandit_flagged", "semgrep_flagged", "and_flagged", "or_flagged"]].mean().to_string())
    print()
    n_errors = df["bandit_error"].notna().sum() + df["semgrep_error"].notna().sum()
    print(f"Tool errors encountered: {n_errors}")


if __name__ == "__main__":
    main()

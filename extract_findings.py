"""
Step 8 (part 1): for the PRs that came back flagged (OR: either tool found a
new finding), re-run both tools and this time keep the actual finding detail
-- rule ID, message, severity, CWE where available, file, line, flagged code
-- not just counts. Writes EVERY finding on the `after` state (not just the
new subset) with an `is_new` column, so pre-existing findings stay visible
for context and `is_new` is an actual filter, not a column that's True on
every row. Only re-scans the OR-flagged PRs, not the full 606.

Run: python3 extract_findings.py
"""
import json
import re
import subprocess

import pandas as pd


def run_bandit_full(path):
    out = subprocess.run(
        ["bandit", "-r", "-f", "json", "-q", path],
        capture_output=True, text=True, timeout=90,
    )
    return json.loads(out.stdout)


def run_semgrep_full(path):
    out = subprocess.run(
        ["semgrep", "--config", "vendor/p_python_resolved.yaml", "--metrics=off",
         "-q", "--json", path],
        capture_output=True, text=True, timeout=150,
    )
    return json.loads(out.stdout)


def bandit_key_and_detail(r):
    code = r.get("code", "")
    line_no = r.get("line_number")
    flagged_line = ""
    for line in code.splitlines():
        m = re.match(r"^\s*(\d+)\s+(.*)$", line)
        if m and int(m.group(1)) == line_no:
            flagged_line = m.group(2).strip()
            break
    key = (r["test_id"], flagged_line)
    filename = r.get("filename")
    detail = {
        "tool": "bandit", "rule_id": r["test_id"], "rule_name": r.get("test_name"),
        "severity": r.get("issue_severity"), "confidence": r.get("issue_confidence"),
        "cwe": (r.get("issue_cwe") or {}).get("id"),
        "message": r.get("issue_text"), "file": filename, "line": line_no,
        "flagged_code": flagged_line, "code_context": read_context(filename, line_no),
    }
    return key, detail


def read_context(file_path, line_no, context=3):
    try:
        with open(file_path, errors="replace") as f:
            all_lines = f.readlines()
    except OSError:
        return ""
    start = max(0, line_no - 1 - context)
    end = min(len(all_lines), line_no + context)
    out = []
    for i in range(start, end):
        marker = ">>" if i == line_no - 1 else "  "
        out.append(f"{marker} {i+1}: {all_lines[i].rstrip()}")
    return "\n".join(out)


def semgrep_key_and_detail(r):
    # extra.lines is a placeholder ("requires login") on Semgrep CE without a
    # logged-in session -- NOT the matched source text. Read the real start
    # line ourselves, single line + whitespace-normalized, mirroring how
    # Bandit findings are matched.
    path = r.get("path")
    start_line = r.get("start", {}).get("line")
    line = read_line(path, start_line)
    key = (r["check_id"], line)
    cwe = r.get("extra", {}).get("metadata", {}).get("cwe")
    if isinstance(cwe, list):
        cwe = cwe[0] if cwe else None
    detail = {
        "tool": "semgrep", "rule_id": r["check_id"], "rule_name": r["check_id"].split(".")[-1],
        "severity": r.get("extra", {}).get("severity"), "confidence": None,
        "cwe": cwe, "message": r.get("extra", {}).get("message"),
        "file": path, "line": start_line,
        "flagged_code": line, "code_context": read_context(path, start_line),
    }
    return key, detail


def read_line(path, line_no):
    try:
        with open(path, errors="replace") as f:
            all_lines = f.readlines()
    except OSError:
        return ""
    if line_no and 1 <= line_no <= len(all_lines):
        return " ".join(all_lines[line_no - 1].split())
    return ""


def all_after_findings_with_new_flag(before_results, after_results, key_fn):
    """Every finding Bandit/Semgrep reports on the `after` state, each tagged
    `is_new` (True = not matched in `before`, i.e. what scan_results.csv's
    counts are built from; False = pre-existing, unchanged by this PR) --
    not just the new subset, so pre-existing findings are visible for context
    and the is_new column is actually meaningful to filter on."""
    before_keys = set()
    for r in before_results:
        k, _ = key_fn(r)
        before_keys.add(k)
    after = {}
    for r in after_results:
        k, d = key_fn(r)
        after[k] = d  # dedupe identical (rule_id, line_text) within after too
    return [{**d, "is_new": k not in before_keys} for k, d in after.items()]


def main():
    scan = pd.read_csv("scan_results.csv")
    scan["bandit_flagged"] = scan["bandit_new_count"].fillna(0) > 0
    scan["semgrep_flagged"] = scan["semgrep_new_count"].fillna(0) > 0
    scan["or_flagged"] = scan["bandit_flagged"] | scan["semgrep_flagged"]
    flagged = scan[scan["or_flagged"]]
    print(f"{len(flagged)} OR-flagged PRs to extract details for")

    all_findings = []
    for i, row in enumerate(flagged.itertuples(), 1):
        pr_dir = row.pr_dir
        bandit_before = run_bandit_full(f"{pr_dir}/before")["results"]
        bandit_after = run_bandit_full(f"{pr_dir}/after")["results"]
        semgrep_before = run_semgrep_full(f"{pr_dir}/before")["results"]
        semgrep_after = run_semgrep_full(f"{pr_dir}/after")["results"]

        for d in all_after_findings_with_new_flag(bandit_before, bandit_after, bandit_key_and_detail):
            all_findings.append({"group": row.group, "repo": row.repo, "number": row.number,
                                  "pr_agent": row.pr_agent, **d})
        for d in all_after_findings_with_new_flag(semgrep_before, semgrep_after, semgrep_key_and_detail):
            all_findings.append({"group": row.group, "repo": row.repo, "number": row.number,
                                  "pr_agent": row.pr_agent, **d})
        print(f"  [{i}/{len(flagged)}] {row.repo}#{row.number} done")

    df = pd.DataFrame(all_findings)
    # is_new first so it's the obvious filter column when opened in a spreadsheet
    cols = ["is_new"] + [c for c in df.columns if c != "is_new"]
    df = df[cols].sort_values(["repo", "number", "is_new"], ascending=[True, True, False])
    df.to_csv("findings_detail.csv", index=False)
    print(f"\n{len(df)} total findings on the `after` state -> findings_detail.csv "
          f"({df['is_new'].sum()} new, {(~df['is_new']).sum()} pre-existing)")
    print()
    print("By rule_id (new only):")
    print(df[df.is_new].groupby(["tool", "rule_id"]).size().sort_values(ascending=False).to_string())
    print()
    print("By group x tool (new only):")
    print(df[df.is_new].groupby(["group", "tool"]).size().to_string())
    print()
    print("CWE coverage (new only):")
    print(df[df.is_new]["cwe"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()

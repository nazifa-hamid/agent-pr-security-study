"""
Pipeline step 6: fetch before/after content for every qualifying .py file in
the sampled PRs (sample_agent_filtered.csv + sample_human_filtered.csv), and
build a flat per-file dataset with GitHub blob links for manual inspection.

Uses raw.githubusercontent.com (CDN, no auth, doesn't touch the GitHub REST
rate limit) since these are public repos and we already have
merge_base_sha/head_sha/file paths from the previous step.

"Before" is fetched at merge_base_sha, NOT base_sha: base_sha is just the base
branch's tip at query time, which drifts as the branch moves and is often not
even an ancestor of head_sha. merge_base_sha is the actual commit the PR
branched from (see fetch_github_pool.py's get_merge_base_sha).

Output:
  data/{agent}/{owner__name}/{number}/before/{path}
  data/{agent}/{owner__name}/{number}/after/{path}
  pr_files_dataset.csv   (one row per PR x qualifying file)

Run: python3 fetch_file_contents.py
"""
import concurrent.futures as cf
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

DATA_DIR = Path("data")
MAX_WORKERS = 16

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "aidev-security-study"})


def raw_url(owner, name, sha, path):
    # quote each path segment, not the whole path, so '/' stays a separator
    encoded_path = "/".join(quote(seg) for seg in path.split("/"))
    return f"https://raw.githubusercontent.com/{owner}/{name}/{sha}/{encoded_path}"


def fetch_raw(url, max_retries=3):
    for _ in range(max_retries):
        try:
            r = SESSION.get(url, timeout=30)
        except requests.RequestException:
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code == 404:
            return None
    return None


def build_tasks(df):
    tasks = []
    for row in df.itertuples():
        owner, name = row.repo.split("/", 1)
        files = row.qualifying_files.split(";") if isinstance(row.qualifying_files, str) else []
        for path in files:
            tasks.append({
                "agent": row.agent, "repo": row.repo, "pr_number": row.number,
                "user": row.user, "merged": row.merged,
                "merge_base_sha": row.merge_base_sha, "head_sha": row.head_sha,
                "owner": owner, "name": name, "file_path": path,
            })
    return tasks


def process_task(t):
    before = fetch_raw(raw_url(t["owner"], t["name"], t["merge_base_sha"], t["file_path"]))
    after = fetch_raw(raw_url(t["owner"], t["name"], t["head_sha"], t["file_path"]))
    if before is None or after is None:
        return None
    pr_dir = DATA_DIR / t["agent"] / f'{t["owner"]}__{t["name"]}' / str(t["pr_number"])
    before_path = pr_dir / "before" / t["file_path"]
    after_path = pr_dir / "after" / t["file_path"]
    before_path.parent.mkdir(parents=True, exist_ok=True)
    after_path.parent.mkdir(parents=True, exist_ok=True)
    before_path.write_bytes(before)
    after_path.write_bytes(after)
    return {
        "group": "human" if t["agent"] == "human" else "agent",
        "agent": t["agent"], "repo": t["repo"], "pr_number": t["pr_number"],
        "user": t["user"], "merged": t["merged"], "file_path": t["file_path"],
        "merge_base_sha": t["merge_base_sha"], "head_sha": t["head_sha"],
        "github_before_url": f'https://github.com/{t["owner"]}/{t["name"]}/blob/{t["merge_base_sha"]}/{t["file_path"]}',
        "github_after_url": f'https://github.com/{t["owner"]}/{t["name"]}/blob/{t["head_sha"]}/{t["file_path"]}',
        "pr_url": f'https://github.com/{t["owner"]}/{t["name"]}/pull/{t["pr_number"]}',
        "local_before_path": str(before_path),
        "local_after_path": str(after_path),
    }


def main():
    agent_df = pd.read_csv("sample_agent_filtered.csv")
    human_df = pd.read_csv("sample_human_filtered.csv")
    tasks = build_tasks(agent_df) + build_tasks(human_df)
    print(f"{len(tasks)} files to fetch (before+after each)")

    rows = []
    done = 0
    with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for result in ex.map(process_task, tasks):
            done += 1
            if result:
                rows.append(result)
            if done % 200 == 0:
                print(f"  {done}/{len(tasks)} processed, {len(rows)} succeeded")

    out = pd.DataFrame(rows)
    out.to_csv("pr_files_dataset.csv", index=False)
    print(f"\nDone: {len(out)}/{len(tasks)} files fetched successfully -> pr_files_dataset.csv")
    print(out.groupby("group").size().to_string())


if __name__ == "__main__":
    main()

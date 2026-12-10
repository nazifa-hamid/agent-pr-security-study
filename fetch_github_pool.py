"""
Build the real (post-file-filter) human vs agent PR pool using the GitHub API,
since the AIDev dataset (v5) no longer ships a human_pull_request table.

Stage A: candidate repos + raw PR lists
  - Agent side: pull from the cached AIDev `pull_request` table (Python repos, closed).
  - Human side: for each candidate repo, list closed PRs via GitHub REST and keep
    the ones NOT authored by a known agent account for that repo and NOT a bot
    (GitHub App "[bot]" suffix, user.type == "Bot", or a named automation account --
    see BOT_LOGIN_PATTERN).
Stage B: ONE deterministic balanced_sample() call per group (fixed seed, capped per
  repo, oversampled), then per sampled PR: fetch /pulls/{n}/files, apply the file
  filters we decided on (.py, status == "modified", drop tests/vendored code -- see
  is_test_or_vendor), and resolve the true pre-divergence commit via the compare API
  (get_merge_base_sha) rather than trusting pulls.base.sha, which is the base branch's
  CURRENT tip, not the PR's actual fork point. Do this once, from scratch, per run --
  do NOT re-sample with a different cap against an old raw pool and merge the two
  (that produced a sample that wasn't reproducible from a single balanced_sample call;
  see git history / the audit that caught it).

Needs: `gh` CLI authenticated (`gh auth status`). Uses `gh api`'s own token directly
via the REST API with the `requests` library.

Run: python3 fetch_github_pool.py
"""
import random
import re
import subprocess
import sys
import time

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

SEED = 20260325
TARGET_PER_GROUP_POST_FILTER = 350
PER_AGENT_TARGET_POST_FILTER = 70
OVERSAMPLE = 1.5
PER_REPO_CAP_IN_SAMPLE = 16         # cap PRs taken from any one repo in the final sample
HUMAN_SCAN_PER_REPO_CAP = 20        # stop scanning a repo's human PRs once we have this many
HUMAN_RAW_POOL_MARGIN = 1.3         # stop scanning repos once raw pool is this far past the oversample need
MAX_REPOS_TO_SCAN_FOR_HUMANS = 300  # absolute safety cap in case yield per repo is poor
PAGES_PER_REPO_CAP = 5              # stop paginating a repo after this many pages (500 PRs)

# Case-insensitive; covers singular/plural test dirs, a "testing/" dir, __tests__/,
# a bare test.py (no underscore) as well as test_*.py / *_test.py, and vendored code.
TEST_VENDOR_PATTERNS = [
    r"(^|/)tests?/", r"(^|/)testing/", r"(^|/)__tests__/",
    r"(^|/)test\.py$", r"(^|/)test_[^/]+\.py$", r"[^/]+_test\.py$",
    r"(^|/)conftest\.py$", r"(^|/)vendor/", r"(^|/)third_party/", r"(^|/)site-packages/",
]

# Catches "foo-bot"/"bot-foo"/standalone "bot"/"robot" (boundary-anchored so it doesn't
# false-positive on surnames like "Talbot"), plus named automation accounts that don't
# use the GitHub App "[bot]" suffix or report user.type == "Bot" (e.g. the audit's
# openshift-cherrypick-robot, which GitHub reports as a plain "User").
BOT_LOGIN_PATTERN = re.compile(
    r"(?i)(^|[-_])(bot|robot)([-_]|$)"
    r"|cherrypick|dependabot|renovate|github-actions|semantic-release"
    r"|greenkeeper|allcontributors|snyk-bot|imgbot|weblate|crowdin|transifex"
)

# Accounts confirmed by hand (bio/behavior, not login string) to be automation,
# that neither the regex nor GitHub's own user.type catches -- GitHub reports both
# as plain "User". Found by spot-checking every unique username's bio in the
# sample, not by login pattern: lablup-octodog's bio literally says "A bot user
# to perform automated repository and project modifications"; openshift-
# cherrypick-robot auto-opens backport PRs. Add future finds here, don't rely on
# username patterns alone -- they have no lexical "bot" signal at all.
KNOWN_BOT_LOGINS = {"openshift-cherrypick-robot", "lablup-octodog"}


def is_test_or_vendor(path):
    return any(re.search(pat, path, re.IGNORECASE) for pat in TEST_VENDOR_PATTERNS)


def is_bot_login(login, user_type=None):
    if not login:
        return True
    if login in KNOWN_BOT_LOGINS:
        return True
    if login.endswith("[bot]"):
        return True
    if user_type == "Bot":
        return True
    return bool(BOT_LOGIN_PATTERN.search(login))


def gh_token():
    out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


SESSION = requests.Session()
SESSION.headers.update({
    "Authorization": f"Bearer {gh_token()}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "aidev-security-study",
})


def gh_get(url, params=None, max_retries=9):
    for attempt in range(max_retries):
        try:
            r = SESSION.get(url, params=params, timeout=30)
        except requests.exceptions.RequestException as e:
            wait = min(2 ** attempt, 60)
            print(f"  network error ({e!r}), retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 429 or (r.status_code == 403 and "rate limit" in r.text.lower()):
            retry_after = r.headers.get("Retry-After")
            if retry_after:
                wait = max(float(retry_after), 5)
            else:
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - time.time(), 5)
            print(f"  rate limited ({r.status_code}), sleeping {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 404:
            return None
        if r.status_code >= 500:
            time.sleep(min(2 ** attempt, 60))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"gh_get failed after retries: {url}")


def load_agent_pool():
    pr = pd.read_parquet(hf_hub_download("hao-li/AIDev", "pull_request.parquet", repo_type="dataset"))
    repo = pd.read_parquet(hf_hub_download("hao-li/AIDev", "repository.parquet", repo_type="dataset"))
    pr["repo"] = pr["repo_url"].str.extract(r"repos/([^/]+/[^/]+)")[0]
    py_repos = set(repo.loc[repo["language"] == "Python", "full_name"])
    a = pr[(pr["state"] == "closed") & pr["repo"].isin(py_repos)].copy()
    a["merged"] = a["merged_at"].notna()
    return a


def agent_usernames_by_repo(agent_df):
    return agent_df.groupby("repo")["user"].apply(set).to_dict()


def scan_human_prs(repo_full, agent_usernames, cap=HUMAN_SCAN_PER_REPO_CAP):
    owner, name = repo_full.split("/", 1)
    found = []
    for page in range(1, PAGES_PER_REPO_CAP + 1):
        r = gh_get(
            f"https://api.github.com/repos/{owner}/{name}/pulls",
            params={"state": "closed", "per_page": 100, "page": page,
                    "sort": "created", "direction": "desc"},
        )
        if r is None:
            break
        batch = r.json()
        if not batch:
            break
        for p in batch:
            user = p.get("user") or {}
            login = user.get("login")
            if login and login not in agent_usernames and not is_bot_login(login, user.get("type")):
                found.append({
                    "repo": repo_full,
                    "number": p["number"],
                    "user": login,
                    "state": p["state"],
                    "created_at": p["created_at"],
                    "closed_at": p["closed_at"],
                    "merged_at": p["merged_at"],
                })
        if len(found) >= cap:
            break
        if len(batch) < 100:
            break
    return found[:cap]


FILES_PAGE_CAP = 3  # up to 300 files; a PR hitting this cap is flagged truncated, not silently cut


def fetch_pr_files(repo_full, number):
    """Returns (pr, files, truncated). truncated=True means the PR has >=300
    changed files and we stopped paginating -- qualifying_files may be incomplete,
    so callers should exclude rather than silently under-report."""
    owner, name = repo_full.split("/", 1)
    pr_r = gh_get(f"https://api.github.com/repos/{owner}/{name}/pulls/{number}")
    if pr_r is None:
        return None, None, False
    pr = pr_r.json()
    files = []
    truncated = False
    for page in range(1, FILES_PAGE_CAP + 1):
        r = gh_get(
            f"https://api.github.com/repos/{owner}/{name}/pulls/{number}/files",
            params={"per_page": 100, "page": page},
        )
        if r is None:
            break
        batch = r.json()
        if not batch:
            break
        files.extend(batch)
        if len(batch) < 100:
            break
        if page == FILES_PAGE_CAP:
            truncated = True
    return pr, files, truncated


def get_merge_base_sha(repo_full, base_sha, head_sha):
    """pulls.base.sha is the CURRENT tip of the base branch, not the commit the PR
    actually branched from -- if the base branch has advanced since, base.sha isn't
    even an ancestor of head.sha, and diffing against it mixes in unrelated later
    base-branch changes. The compare API's merge_base_commit is the real fork point."""
    owner, name = repo_full.split("/", 1)
    r = gh_get(f"https://api.github.com/repos/{owner}/{name}/compare/{base_sha}...{head_sha}")
    if r is None:
        return None
    return r.json().get("merge_base_commit", {}).get("sha")


def qualifying_py_files(files):
    out = []
    for f in files:
        path = f["filename"]
        if not path.endswith(".py"):
            continue
        if f["status"] != "modified":
            continue
        if is_test_or_vendor(path):
            continue
        out.append(path)
    return out


def balanced_sample(df, n_target_oversampled, per_repo_cap, group_col=None):
    df = df.sample(frac=1, random_state=SEED)  # shuffle
    picked, per_repo = [], {}
    if group_col:
        groups = {g: 0 for g in df[group_col].unique()}
        per_group_target = n_target_oversampled // len(groups)
        for _, row in df.iterrows():
            g = row[group_col]
            if groups[g] >= per_group_target:
                continue
            r = row["repo"]
            if per_repo.get(r, 0) >= per_repo_cap:
                continue
            picked.append(row)
            per_repo[r] = per_repo.get(r, 0) + 1
            groups[g] += 1
            if all(v >= per_group_target for v in groups.values()):
                break
    else:
        for _, row in df.iterrows():
            if len(picked) >= n_target_oversampled:
                break
            r = row["repo"]
            if per_repo.get(r, 0) >= per_repo_cap:
                continue
            picked.append(row)
            per_repo[r] = per_repo.get(r, 0) + 1
    return pd.DataFrame(picked)


def filter_with_files(sample_df, label):
    kept = []
    for i, row in enumerate(sample_df.itertuples(), 1):
        pr, files, truncated = fetch_pr_files(row.repo, row.number)
        if pr is None or files is None:
            continue
        if truncated:
            print(f"  [{label}] {row.repo}#{row.number}: >={len(files)} files, "
                  f"truncated at the {FILES_PAGE_CAP}-page cap -- excluding", file=sys.stderr)
            continue
        qual = qualifying_py_files(files)
        if qual:
            merge_base_sha = get_merge_base_sha(row.repo, pr["base"]["sha"], pr["head"]["sha"])
            if merge_base_sha is None:
                continue
            kept.append({
                "repo": row.repo, "number": row.number,
                "agent": getattr(row, "agent", "human"),
                "user": row.user, "merged": pr.get("merged_at") is not None,
                "base_sha": pr["base"]["sha"], "head_sha": pr["head"]["sha"],
                "merge_base_sha": merge_base_sha,
                "n_qualifying_py_files": len(qual),
                "qualifying_files": ";".join(qual),
            })
        if i % 50 == 0:
            print(f"  [{label}] {i}/{len(sample_df)} checked, {len(kept)} pass file filter")
    return pd.DataFrame(kept)


def main():
    random.seed(SEED)

    print("Loading agent PR pool from AIDev dataset...")
    agent_df = load_agent_pool()
    print(f"  {len(agent_df):,} closed agent PRs in Python repos")
    usernames_by_repo = agent_usernames_by_repo(agent_df)

    # How many raw human candidates we actually need before file-filtering, with a
    # margin on top so we stop scanning repos as soon as we plausibly have enough
    # (rather than scanning a fixed, possibly-wasteful number of repos).
    human_oversample_target = int(TARGET_PER_GROUP_POST_FILTER * OVERSAMPLE)
    scan_stop_threshold = int(human_oversample_target * HUMAN_RAW_POOL_MARGIN)

    repo_counts = agent_df["repo"].value_counts()
    candidate_repos = list(repo_counts.index[:MAX_REPOS_TO_SCAN_FOR_HUMANS])
    print(f"Need ~{scan_stop_threshold} raw human PR candidates; scanning top repos by agent PR "
          f"count (cap {len(candidate_repos)}) and stopping early once we have enough...")

    human_raw = []
    repos_scanned = 0
    for i, repo_full in enumerate(candidate_repos, 1):
        found = scan_human_prs(repo_full, usernames_by_repo.get(repo_full, set()))
        human_raw.extend(found)
        repos_scanned = i
        if i % 10 == 0 or i == len(candidate_repos):
            print(f"  [{i}/{len(candidate_repos)}] repos scanned, {len(human_raw)} human PR candidates so far")
        if len(human_raw) >= scan_stop_threshold:
            print(f"  reached {len(human_raw)} candidates after {i} repos, stopping scan early")
            break

    print(f"Scanned {repos_scanned} repos for human PRs.")
    human_raw_df = pd.DataFrame(human_raw)
    human_raw_df.to_csv("pool_human_raw.csv", index=False)
    print(f"Human raw pool: {len(human_raw_df):,} PRs across {human_raw_df['repo'].nunique()} repos -> pool_human_raw.csv")

    agent_raw_df = agent_df[["repo", "number", "agent", "user", "state", "created_at", "closed_at", "merged_at"]].copy()
    agent_raw_df.to_csv("pool_agent_raw.csv", index=False)
    print(f"Agent raw pool: {len(agent_raw_df):,} PRs -> pool_agent_raw.csv")

    human_n_over = min(human_oversample_target, len(human_raw_df))
    agent_n_over = min(int(PER_AGENT_TARGET_POST_FILTER * OVERSAMPLE) * agent_raw_df["agent"].nunique(),
                        len(agent_raw_df))

    human_sample = balanced_sample(human_raw_df, human_n_over, PER_REPO_CAP_IN_SAMPLE)
    agent_sample = balanced_sample(agent_raw_df, agent_n_over, PER_REPO_CAP_IN_SAMPLE, group_col="agent")
    print(f"Oversampled: {len(human_sample)} human, {len(agent_sample)} agent candidates queued for file-filtering")

    print("Fetching files for human sample and applying filters...")
    human_kept = filter_with_files(human_sample, "human")
    human_kept.to_csv("sample_human_filtered.csv", index=False)
    print(f"Human PRs passing file filter: {len(human_kept)} -> sample_human_filtered.csv")

    print("Fetching files for agent sample and applying filters...")
    agent_kept = filter_with_files(agent_sample, "agent")
    agent_kept.to_csv("sample_agent_filtered.csv", index=False)
    print(f"Agent PRs passing file filter: {len(agent_kept)} -> sample_agent_filtered.csv")
    print(agent_kept.groupby("agent").size().to_string())

    print("\n--- Summary ---")
    print(f"Human: {len(human_kept)} / target {TARGET_PER_GROUP_POST_FILTER}")
    print(f"Agent: {len(agent_kept)} / target {TARGET_PER_GROUP_POST_FILTER} "
          f"({PER_AGENT_TARGET_POST_FILTER} x {agent_raw_df['agent'].nunique()} agents)")


if __name__ == "__main__":
    main()

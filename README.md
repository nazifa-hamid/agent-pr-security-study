# Security warnings in AI-agent and human pull requests

A small empirical study of Python pull requests (PRs). Work in progress.

## Why I did this

I am interested in the security of code written by large language models (LLMs) and wanted to learn how empirical studies of code security are done. So, I took the method of Sajadi et al. [1], which checks AI-written patches on the SWE-bench benchmark for new security problems, and applied it to real PRs on GitHub. Real PRs are messier and noisier than benchmark patches, but they go through code-review and show whether they get merged into projects.

## Questions

1. **Labels:** How reliable is it to call a PR "human" or "agent" based on who opened it?
2. **Prevalence:** How often do PRs add real security weaknesses?
3. **AI involvement:** Do PRs with AI involvement add more weaknesses, and are those PRs still merged?

## Data and method

![Study pipeline](figures/pipeline.svg)

*Figure 1. Agent PRs come from the AIDev dataset [2]. Human-account PRs were collected from the GitHub API in repositories with agent activity, then split by whether the PR text or commits disclose AI use. All groups go through the same pipeline.*

I kept closed PRs (merged or not) in Python repositories, with at least one changed `.py` file that is not a test or vendored file and removed bot accounts and PRs with more than 300 changed files.

| Group | PRs | Source | Created |
|---|---|---|---|
| Agent (Claude Code, Codex, Copilot, Cursor, Devin, Jules) | 338 | AIDev | Jan 2025 – Mar 2026 |
| Human account, AI use disclosed | 115 | GitHub API | mostly late 2026 |
| Human account, no disclosure found | 153 | GitHub API | mostly late 2026 |

For each changed file I took two versions: *before*, at the merge base (the commit the PR branch started from), and *after*, at the PR's last commit. I ran Bandit and Semgrep on both and kept only warnings that appear after but not before. I then read every new warning in the context of the full file and labeled it as a real weakness, a false positive (a warning that is not a real problem), or pre-existing (the problem was already there and the PR only edited that line).

## Results

**Q1. Labels are unreliable.** 115 of 268 human-account PRs (43%) disclose AI use, for example with an agent footer ("Generated with Claude Code"), a co-author line, or a statement in the PR body. I checked all 115 by hand. AIDev finds agent PRs with fixed rules (branch names like `codex/`, the Devin bot account, a `Co-Authored-By: Claude` commit line). These rules would miss at least 41 of the 115 (36%). Disclosure was detected by pattern matching over PR titles, bodies, commit messages and branch names, which covers more signals than AIDev's identity-based rules but is not exhaustive: authors describe AI involvement in open-ended ways (e.g. "a coding assistant contributed").

**Q2. Q2. Tool warnings often overstate and real weaknesses are rare..**

| Group | PRs with any new warning | New warnings | Real, added by the PR |
|---|---|---|---|
| Agent | 30 / 338 (8.9%) | 67 | 1 |
| Human, AI disclosed | 8 / 115 (7.0%) | 12 | 0 |
| Human, no disclosure | 5 / 153 (3.3%) | 9 | 1 |

Of the 88 new warnings, 83 (94%) were false positives and 22 (25%) were pre-existing. Common false positives were `assert` statements, fixed `subprocess` commands, and keyword matches such as `token_type="bearer"` flagged as a password. Two warnings were real weaknesses added by the PR, both low severity: an HTTP client created with certificate checks turned off (`verify=False`, agent PR), and a check on user search input replaced by an `assert` that Python can skip (human PR).

**Q3. No clear difference after review.** Before review, agent PRs had more warnings than human PRs without disclosure (8.9% vs 3.3%, Fisher's exact test p = 0.024). This is not significant after correcting for three comparisons, and after manual review the counts are 1, 0 and 1 real weaknesses. PRs with warnings were not rejected more often: 21 of 30 flagged agent PRs (70%) were merged, compared with 62% of all agent PRs, and both PRs with real weaknesses were merged.

## Limitations

- **Different times and repositories.** Agent PRs are from 2025 to early 2026; human-account PRs are mostly from late 2026. The groups share only 19 repositories.
- **Not task-matched.** Sajadi et al. compare AI and developer patches for the same issue. Here each PR solves a different task, so group differences are observational.
- **Disclosure detection is incomplete.** Some PRs in the "no disclosure" group likely involved AI, and undisclosed AI use cannot be detected.
- **Small numbers.** With so few real weaknesses, the study cannot detect small differences between groups.
- **Tools and review.** Each file is scanned on its own, so problems that span files are missed, and both tools miss real issues. One person did the review. Matching warnings by line text counts some edited lines as new; the pre-existing label corrects this by hand.

## Repository

- `fetch_github_pool.py`: build the agent pool (from AIDev) and the human-account pool (from the GitHub API)
- `finalize_sample.py`, `finalize_sample_v2.py`, `finalize_sample_v3.py`: draw the samples and apply exclusions (bots, AI disclosure)
- `fetch_file_contents.py`: download the before and after version of each changed file
- `run_full_scan.py`, `extract_findings.py`: run Bandit and Semgrep and extract new warnings
- `test_aidev_detection_recall.py`: apply AIDev's detection rules to the disclosed PRs
- `sample_*.csv`, `pr_classification.csv` (why each human-account PR was moved or excluded), `pool_human_raw.csv`, `pr_files_dataset.csv`: samples, exclusion reasons and file lists
- `scan_results.csv`, `findings_detail.csv`, `manual_labels.csv`, `aidev_detection_recall.csv`: results

Not included: the downloaded source files (`data/`, re-create with `fetch_file_contents.py`), the raw agent pool (re-built from AIDev by `fetch_github_pool.py`), and the Semgrep rules file. To get the rules, run `mkdir -p vendor && curl -L https://semgrep.dev/c/p/python -o vendor/p_python_resolved.yaml`. Install the tools with `pip install -r requirements.txt`; the GitHub scripts use the token from `gh auth token`.

## References

1. A. Sajadi, K. Damevski, P. Chatterjee. *Are AI-Generated Fixes Secure? Analyzing LLM and Agent Patches on SWE-bench.* arXiv:2507.02976.
2. H. Li et al. *AIDev: Studying AI Coding Agents on GitHub.* arXiv:2602.09185. Dataset: huggingface.co/datasets/hao-li/AIDev
3. Bandit (PyCQA), github.com/PyCQA/bandit; Semgrep Community Edition, semgrep.dev

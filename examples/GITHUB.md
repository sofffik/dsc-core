# Measure reuse on a pull request

The [workflow template](github-pull-request.yml) answers one question. How much
of the next-byte scoring work can DSC reuse after this edit? It posts no
comments and makes no judgement about bugs or whether a change should merge.

1. In a repository with DSC Core at the root, copy the template to
   `.github/workflows/dsc-reuse.yml`. Review and merge it into the trusted base.
2. Open a pull request against that base. Start with a small change in the
   middle of a long Python or Markdown file.
3. In **Actions**, open **DSC Core reuse report** and read the job summary.

Each run trains the example predictor on the base package for 100 steps.
It scores the old version of each changed file from scratch, then uses that
result to score the proposed version. There is no cache across runs. A high
reuse count alone cannot tell you whether the whole CI job runs faster.

The summary counts only positions in the proposed files. Mean loss is the
average surprise of the actual next byte, weighted by the number of scored
positions per file. Only regular UTF-8 files of [supported types](../dsc_core/review.py)
are eligible. A pair is skipped if either blob exceeds 250,000 bytes.
Deletions and files of at most 16 bytes contribute no new positions.

The example runs on a GitHub-hosted runner with read-only repository access.
It uses the built-in checkout token for the fetch and needs no user secrets.
The proposed commit is read as Git objects. Only base code is imported and
only aggregate numbers go to the summary. If the pull request advances during
the fetch, the job stops. Keep workflow changes under review, since a pull
request can also change the workflow itself.

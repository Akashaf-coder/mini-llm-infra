# 0007 — Commit history is preserved verbatim, placeholder author included

**Status**: accepted (publishing decision, 2026-11-19)

## Context

The repository was initialised locally during development, so the first 23 commits carry
a placeholder identity (`mini-llm-infra <dev@mini-llm-infra.local>`) instead of the
project owner. Later commits use the owner's GitHub identity
(`Akashaf-coder <51738896+Akashaf-coder@users.noreply.github.com>`).

Rewriting the authors of every commit is possible (`git filter-branch`), but it changes
**all** commit hashes. The benchmark datasets depend on those hashes:

* every `results/<date>/<experiment>/environment.json` records the `git_commit` that
  produced it;
* `results/README.md` and `docs/decisions/0004`, `0005`, `0006` cite specific hashes;
* the whole project's claim is that a number can be traced back to the exact code state.

## Decision

Keep the history exactly as committed. Do not rewrite authorship.

New commits are authored by the owner, so the visible contribution history grows from
here, and the provenance of the measured data stays intact.

## Consequences

* GitHub's contribution graph does not credit the first 23 commits to the owner. This is
  a known and accepted cosmetic cost.
* Every recorded `git_commit` in the dataset resolves to a commit that still exists.
* If the history is ever rewritten (e.g. before a public launch), the following must
  happen in the same change:
  1. generate `docs/commit-map.md` with old → new hashes;
  2. update `results/README.md` to point at the mapping;
  3. never edit the recorded `environment.json` files — they are evidence, and the
     mapping is what explains the difference.

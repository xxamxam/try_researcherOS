Use the skill `literature-cluster-orchestrator` (.cursor/skills/literature-cluster-orchestrator/SKILL.md).

Run the full multi-agent protocol (partition → worker findings → cross-judgments → orchestrator clusters + Related Work) for this staged literature job.

## Research question
Compare the three selected papers in the setting of adversarial prediction with limited advice under a fixed quota \(M\). For each paper, state what the algorithm selects and observes, how the loss and comparator are defined, and what regret bound is proved. Cite the relevant theorem numbers or sections. If the set loss is defined as a sum, show how the bound changes when the loss is averaged over the set. Separately, determine whether any of the papers provides simultaneous regret guarantees for the predictor and the observed set along the same trajectory.

## Staged inputs (already selected by the user)
- Papers JSON: `/Users/ilgam/my_files/study/1_asp/ai_research/tree/try_researcherOS/koi-structure/literature/aad7243b0cd51aac_20261210T143806/input.json`
- Output directory: `/Users/ilgam/my_files/study/1_asp/ai_research/tree/try_researcherOS/koi-structure/literature/aad7243b0cd51aac_20261210T143806/`
- run_id: `aad7243b0cd51aac_20261210T143806`
- query_hash: `aad7243b0cd51aac` (question fingerprint only — not the directory name)

## Selected papers (3)
1. Regret in Online Combinatorial Optimization
   2014 · Jean-Yves Audibert, Sébastien Bubeck, Gábor Lugosi
   https://arxiv.org/abs/1204.4710
2. Multi-armed Bandit with Additional Observations
   2018 · Donggyu Yun, Alexandre Proutière, Sumyeong Ahn, Jinwoo Shin, Yung Yi
   https://doi.org/10.1145/3179416
3. Prediction with Limited Advice and Multiarmed Bandits with Paid Observations
   2014 · Yevgeny Seldin, Peter Bartlett, Koby Crammer, Yasin Abbasi-Yadkori
   https://proceedings.mlr.press/v32/seldin14.html

## Required outputs (write under the output directory)
Follow the skill storage contract exactly:
- `input.json` is already written — read papers + abstracts from it (fetch PDF/HTML text when useful)
- `workers/wXX_findings.json`, `workers/wXX_judgments.json`
- `findings.json`, `similarity.json`
- `related_work.draft.md`, then critic→revise → `related_work.md`, `rw_critique.json`, `report.md`
- In `report.md` / cluster UI: each paper under a cluster must show **TLDR**, **answer to the question**, and **quotes** (from findings)
- `index.json` (machine-readable manifest for the UI; include both `run_id` and `query_hash`)
- Upsert this run into `../index.json` keyed by **`run_id` only** (never replace other history rows that share the same question / query_hash)

Do not invent paper titles. Every selected paper must land in a primary cluster.
Related Work must be continuous survey prose with contrast across groups
(`[1, 2, 3]` vs `[4, 5]`), never one paragraph/heading per cluster.
After the draft Related Work, run the RW Critic (does it answer the research question?)
and revise from the comments (up to 2 rounds) before finalizing `report.md`.
When finished, leave `report.md` ready for the Literature page to poll and render.

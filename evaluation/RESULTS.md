# Day 4 evaluation · Citation repair

**Keep citation repair opt-in.** Repair changed three refusals into answers. Review of the supplied passages found full support for two of those answers. The verifier also accepted a timing recommendation whose citation described rankings and scores.

## Experiment

The [50 synthetic questions](holdout_v1.json) cover the same 10 seed documents and 55 indexed chunks used during development. The dataset has 30 answerable questions and 20 that require abstention. The original run completed all 50 without technical errors. The [protocol](HOLDOUT.md) describes the categories and labels.

The [paired replay](compare_repair.py) kept each draft and its ranked passages fixed. Only five refusals qualified for repair, based on their failure reason. The model selected source numbers once per eligible draft. The application attached citations to existing sentences and checked the result with the evidence verifier. Two explicit model abstentions were ineligible. The other 43 decisions were unchanged.

The questions informed subsequent development. Treat this comparison as a regression benchmark. A fresh evaluation on independently labeled questions and documents is needed to estimate generalization.

## Abstention decisions

| Measure | Original | Repair replay v2 |
| --- | ---: | ---: |
| Agreement with the expected answer-or-abstain decision | 43/50 (86%) | 46/50 (92%) |
| Correct abstentions | 20/20 | 20/20 |
| False abstentions | 7/30 | 4/30 |
| Answerable questions receiving an answer | 23/30 | 26/30 |

Agreement rose by 6 percentage points. This metric checks whether the system answered when expected. It gives no credit or penalty for the factual content of an answer. The original 23 returned answers were outside the repair review, so overall answer accuracy remains unmeasured. All five eligible cases were answerable. This replay therefore provides no direct test of repair on questions requiring abstention.

## Retrieval on the 30 answerable questions

| Cutoff | At least one reference retrieved | All references retrieved |
| --- | ---: | ---: |
| Top 1 | 22/30 | 16/30 |
| Top 3 | 27/30 | 22/30 |
| Top 5 | 29/30 | 23/30 |

These are exact chunk-ID matches. Other passages may also support a correct answer. Citation repair reused these rankings.

## Review of the five attempts

| ID | Initial reason | Decision | Added calls | Added seconds |
| --- | --- | --- | ---: | ---: |
| h004 | Missing citations | Accepted | 2 | 2.9046 |
| h014 | Incorrect attribution | Rejected by verifier | 2 | 2.4767 |
| h016 | Missing citations | Accepted | 2 | 3.5337 |
| h026 | Invalid citation placement | Repair declined | 1 | 0.5369 |
| h027 | Incorrect attribution | Accepted | 2 | 9.0429 |

The following review compares each newly accepted answer with its attached passages. It is a qualitative check of these three cases only.

- **h004 · Supported.** The paragraph, line and sentence boundaries appear in the correct order in `[S1]` (`chunking_chunk_2`).
- **h016 · Partially supported.** `[S2]` (`reranking_chunk_3`) supports the extra computation from scoring more pairs. The recommendation to log reranking duration cites `[S4]` (`observability_chunk_2`), which discusses candidates and relevance scores. The [latency section](../data/raw/seed/observability.md#latency) in `observability_chunk_4` explicitly names reranking latency. That passage was absent from the cited evidence. Check the saved ranking below to distinguish a retrieval miss from a citation selection error. Preserve the original output.
- **h027 · Supported.** `[S2]` (`reranking_chunk_2`) explains both top-k limits and why only a subset reaches generation. `[S4]` (`reranking_chunk_1`) describes how the reranker selects the strongest candidates. The first passage suffices for the top-k distinction.

## Incremental cost

The completed v2 replay used **9 extra model calls and 18.49 seconds**. This averages 3.699 seconds per eligible draft and 0.370 seconds across all 50 questions. The original mean was 2.872 seconds. Adding the replay overhead gives an estimated mean of 3.242 seconds. This estimate combines two runs and cannot establish production latency. h027 alone accounted for about 49% of the added time.

Counts refer to application-level model calls. They exclude SDK retries, the earlier failed v1 attempt and separate diagnostics.

## Reproduce and inspect

The replay used `nvidia/nemotron-3.5-lightning-30b-a3b`, temperature 0.2 and a 2,048-token cap. The original retrieval used 10 candidates and 5 final passages. The holdout dataset fingerprint was `6864968de040e0612dc99a52f4fe2f6a1b3fc8db7ec675f56bc4921d9051a297`.

From the project root, with the original local index and saved baseline, validate without inference and inspect the h016 ranking in PowerShell.

```powershell
python -m evaluation.compare_repair
$run = Get-Content evaluation/results/holdout_v1/run.json -Raw | ConvertFrom-Json
$run.results.h016.retrieved_sources
```

If `observability_chunk_4` appears, the repair skipped an available reference. Otherwise the labeled timing passage was missing from the final context. Check any alternative passages before concluding that the entire context lacked timing evidence.

On a fresh checkout, follow [the holdout protocol](HOLDOUT.md) to create the local baseline. Running `python -m evaluation.compare_repair --run` uses the NVIDIA endpoint for pending repairs and resumes a matching checkpoint. Model outputs can vary. Keep the generated files under `evaluation/results/` local. Review `repair_replay_v2/summary.md`, `attempts.json` and `review.json` together.

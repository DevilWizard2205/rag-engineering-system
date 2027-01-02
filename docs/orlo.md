# Orlo v1 benchmark

Can a retriever find **every passage needed** when the documents are about a different subject from the development set?

The [40 passages](../evaluation/day8/corpus.json) come from eight fictional island handbooks. They cover transport, freight, local routes, an archive, an observatory, a darkroom, a hostel and a festival. The [50 questions](../evaluation/day8/questions.json) and [protocol](../evaluation/day8/manifest.json) were committed in [379a71e](https://github.com/DevilWizard2205/rag-engineering-system/commit/379a71e602b15e6cae2801b7ee6d92d3bf9e33e5) before the first ranking run. The application baseline is `0aa712b`.

| Question type | Count | Required decision |
| --- | ---: | --- |
| Single passage | 15 | Answer using one passage |
| Multiple passages | 10 | Combine two passages for eight questions and three for two |
| Challenge | 5 | Apply a cutoff, exception or calculation |
| Missing information | 10 | Withhold a fact absent from the handbooks |
| Underspecified | 10 | Withhold a specific outcome when a decisive detail is missing |

The corpus and labels were authored together. This is a small synthetic transfer test. It cannot establish production accuracy or independence from the question author. A reasonable conditional explanation on an underspecified question can disagree with this strict abstention policy. Record that separately in review. Keep v1 fixed if it guides future changes and use fresh, independently labeled data for later claims.

## First CPU run

The [saved rankings](../evaluation/day8/baseline.json) contain one ordered top five per stage per answerable question, plus per-query timings. All four rankings came from **one** call to the production hybrid search per question. A second process with a fresh temporary index reproduced all 120 ordered lists. Times varied.

| Stage | Hit@1 | Hit@5 | Mean recall@5 | All@5 | Multi-passage All@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 27/30 | 28/30 | 90.00% | 26/30 | 8/10 | 0.9167 |
| Dense | 30/30 | 30/30 | 97.22% | 28/30 | 8/10 | 1.0000 |
| Reciprocal rank fusion | 28/30 | 30/30 | 96.67% | 28/30 | 8/10 | 0.9467 |
| Fusion with reranking | 30/30 | 30/30 | 96.67% | 28/30 | 8/10 | 1.0000 |

Reranking put the expected passage first for `o002` and `o012`, moving Hit@1 from 28 to 30 relative to fusion. It left the number of complete top fives unchanged. Dense search alone had slightly higher mean recall than reranked fusion in this run. There is no clear win for the more complex pipeline on these 30 questions.

| Case | Evidence missing from the first five |
| --- | --- |
| `o017` | Every method finds the store that receives glass parcels but misses `freight-4`, the proof required for pickup. |
| `o023` | Only dense search finds `hostel-2`, which locates the night safe. The arrival instructions alone omit the entrance. |
| `o025` | Dense misses `observatory-2`, the step-free access instructions. Fusion and reranking retain it. |

For example, in `o017` a search can put the right destination first and still leave the generator guessing about the required documents. That question contributes 1 to Hit@5, 0.5 to recall@5 and 0 to All@5.

Full local search took **129.31 ms p50** and **198.25 ms p95** on the first run. These are nearest-rank percentiles across 30 sequential queries, including the first query, on Linux x86-64 with CPU PyTorch and two intra-op threads. Timings include query embedding, search, fusion, recording and reranking. Model loading, indexing, generation, API transport and scoring are excluded. This measurement cannot compare the cost of the individual stages.

## Run from the repository root

Use the [development environment](../README.md#1-install-in-a-new-environment). The first two commands need no API key, model weights, server or persistent database.

```powershell
python -m evaluation.day8
python -m evaluation.day8 --baseline
```

The default command checks the manifest, data fingerprints, IDs, category counts and verbatim evidence excerpts. These checks catch edits and broken references. They cannot establish whether the excerpts logically support every answer. The second command recomputes the scores from the saved rankings.

### Repeat local retrieval

```powershell
python -m evaluation.day8 --retrieval
```

The first run may download the two pinned Hugging Face snapshots, about 182 MB of weights. These revisions can differ from files already cached for other scripts. If both complete snapshots are cached, `HF_HUB_OFFLINE=1` enables offline loading. For the closest CPU reproduction use the [Linux constraints](../requirements/linux-cpu.txt) and set `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 2 before launching Python.

The runner checks the application source fingerprint, indexes only fixed passage bodies in a temporary Chroma directory and builds BM25 in corpus order. This bypasses file parsing and chunk selection. Neither the API index nor the seed index is opened. The questions go through `HybridRetriever.search` without gold answers, document labels or evidence quotes. BM25 and dense search each supply ten candidates. RRF uses a rank constant of 60 and keeps ten. A cross-encoder reranks those ten and returns five. The runner observes the inputs and output of the existing fusion component. Each new local run replaces only `evaluation/results/orlo_v1/retrieval.json`.

For K of 1, 3 and 5, Hit counts questions with at least one reference in the first K. All counts those with every reference. Recall averages the fraction found per question with equal weight for each question. MRR@5 averages the reciprocal rank of the first reference, with zero for a miss. The 20 abstention cases have no retrieval labels and are excluded from every retrieval score.

### Optional live generation and review

**No live generation score is included here.** Only `--run` sends data to NVIDIA. It uses the existing local `NVIDIA_API_KEY` and sends synthetic questions, retrieved passages and generated drafts for verification. No FastAPI service key is needed. The baseline enables evidence verification and disables citation repair. A complete pass can make 50 generation calls and up to 50 verification calls, before provider retries or interrupted attempts.

```powershell
python -m evaluation.day8 --run
python -m evaluation.day8 --report
```

Run one process at a time. Each completed question is saved atomically in `evaluation/results/orlo_v1/run.json`. A technical error stops the run with the question pending. Repeat `--run` to resume in the same environment. Keep the output folder together and move it aside before a new experiment. The runner rejects changes to the baseline implementation for a new run and checks recorded versions on resume. The NVIDIA model is addressed by name and its outputs can vary.

After completion, edit only the three `grades` fields for each returned answer in `evaluation/results/orlo_v1/review.json`. Use JSON `true`, `false` or `null` for ungraded. Re-run `--report` locally to count reviewed answers. The original answer and its numbered context are checked against the checkpoint.

| Grade | Review question |
| --- | --- |
| `correct` | Does the answer address all requested parts and agree with the reference or correctly identify what cannot be known? |
| `faithful` | Does the retrieved context support every factual claim, including qualifications and calculations? |
| `citations_supported` | Do the attached markers support each claim at its point of use, with no unsupported or misplaced citations? |

The report counts passes and graded answers separately for each dimension. Unreviewed answers stay ungraded. Decision agreement covers all 50 answer-or-abstain choices. False abstentions use the 30 answerable cases and missed abstentions use the 20 expected abstentions. Live latency covers the full pipeline call, including verification when used, with the same percentile convention. Automated verification alone cannot establish answer correctness.

## Replay a second verifier

This experiment asks a narrow question. Given exactly the same released answers and source markers, which responses would an additional verifier withhold? The serving pipeline and the original benchmark stay unchanged. Previously withheld drafts are absent from the checkpoint, so this experiment cannot recover a false abstention.

Start with a completed local `evaluation/results/orlo_v1/run.json`. This command validates the original run, checks for saved progress and lists the number of pending judgments. It makes no model calls, loads no weights and writes nothing.

```powershell
python -m evaluation.day8.replay
```

The offline diagnostics highlight two different situations. An answer with a missing reference needs checking for invented details. An abstention with all expected passages present warrants a look at generation and verification. Passage IDs alone cannot establish either failure.

### Optional NVIDIA replay

Only the first command below contacts NVIDIA. It uses the original generation settings and sends the question, saved answer and cited passages with their original marker numbers. References, expected decisions, uncited text, IDs and review grades stay local. Budget one additional judge call per pending answer plus any retries. It skips retrieval, drafting and the original abstentions.

```powershell
python -m evaluation.day8.replay --run
python -m evaluation.day8.replay --report
```

The [second verifier](../evaluation/day8/second_pass.py) requires enough evidence to determine the requested facts, a complete response, internal consistency, factual support and correctly attributed citations. It treats a conditional rule differently from evidence that a specific event occurred. The existing local checks verify the returned quotations. Any failed check withholds that response for this comparison only.

Run one process at a time. Completed judgments are saved atomically in `evaluation/results/orlo_verifier_v1/replay.json`. It contains checks, timings and experiment metadata. The original checkpoint and review remain read-only. A provider failure or malformed verdict leaves the item pending. Repeat `--run` to continue. A changed run, judge implementation or model configuration invalidates saved progress. Archive the old replay directory before starting a different experiment.

The offline report compares decisions over the full original set and lists both prevented misses and new false abstentions by ID. Each gain or loss changes agreement by two percentage points on 50 questions. A decision gain can still remove useful answers, including a reply that correctly explains missing information. If the matching review exists, the report splits its grades between withheld and retained answers. Null grades stay ungraded. Timing percentiles cover the extra judge step on completed answers only.

The same model provides the second opinion. Its verdicts may vary, and these cases informed the experiment. Compare reviewed failures removed against reviewed correct answers lost, then repeat on fresh data before considering a production change.

### Diagnose a verifier that rejects nearly everything

Use a small control experiment before paying for another replay. One invented passage explicitly confirms a concert venue. The other describes the same venue as a fallback if it rains. The question and proposed answer are identical. A useful judge should accept the confirmed case and reject the conditional case.

Preview the four checks offline.

```powershell
python -m evaluation.day8.probe
```

For a live comparison, run the following command once. It makes four NVIDIA calls plus any SDK retries, using the model settings in the manifest. The probe never reads saved answers or grades. It prints the synthetic judgments to the console and writes no checkpoints. Repeating the command starts all four calls again.

```powershell
python -m evaluation.day8.probe --run
```

Within each pair, `original` uses the replay prompt. The `schema_only` variant replaces just the negative JSON example and its formatting instruction with a description of the field types. The same parser and local evidence checks run for both. The original prompt, application and replay fingerprints remain unchanged.

| Field | Meaning |
| --- | --- |
| `raw` | Model response text before parsing and local checks |
| `local_vetoes` | Checks that passed in the model response and failed after local validation |
| `failed` | All failed checks after local validation |
| `accepted` | Final decision, or null for a malformed judgment |

If only the schema-only prompt separates the cases, the formatting example merits further investigation. If both variants reject the confirmed case, inspect the raw flags and local vetoes before changing thresholds. If both accept the conditional case, neither distinguished a fallback from an actual event. One pair per variant cannot establish a cause or measure benchmark improvement.

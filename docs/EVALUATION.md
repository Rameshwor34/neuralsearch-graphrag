# Answer evaluation: definitions, split, and failure causes

What the answer layer is scored on, how each number is computed, and what the
numbers do **not** say. Every figure here comes from
`results/scifact/answer_eval.json` (the official run),
`results/scifact/answer_eval_split.json` (the analysis run) and
`results/scifact/coverage_stemming.json` (the word-form test).

Reproduce:

```bash
python benchmarks/evaluate_answers.py --dataset scifact --queries 300 --mode hybrid
python benchmarks/analyse_answers.py  --dataset scifact --queries 300 --mode hybrid
python benchmarks/evaluate_stemming.py --dataset scifact --queries 300 --mode hybrid
```

## 1. What the judgments can settle

BEIR ships relevance judgments per document, not reference answers. So the only
answer-level question with a ground truth is: **are the documents the answer
cites documents the judges marked relevant?** The prose itself is not scored.

Faithfulness against reference answers is **not measured and not claimed**. That
needs reference answers or a fixed judge; neither exists in this repository yet.

What is measured without references is *support*: for each answer sentence, the
share of its content words (stemmed) found in the passages the sentence cites,
averaged over sentences (`neuralsearch.rag.guard.faithfulness`). `score_answer`
reports it per query and `summarise` as `mean_faithfulness`. The extractive
writer copies sentences, so it scores 1.0 and the number carries information only
for model-written answers, where the service also uses it as a gate
(`NEURALSEARCH_MIN_FAITHFULNESS`).

## 2. Definitions

| Name | Definition | Where |
|---|---|---|
| citation precision | mean over answered queries of (cited passages judged relevant) / (cited passages) | `neuralsearch/rag/evaluate.py` |
| citation precision, refusals as zero | same, but every query that refused counts as 0 and stays in the denominator | `benchmarks/analyse_answers.py` |
| coverage | share of the query's content terms (lower-cased, stopwords removed) that appear in the numbered evidence; whole-word match | `neuralsearch/rag/answer.py` |
| refusal | the answerer returns `method="none"`: no evidence, or coverage below 0.5 | `neuralsearch/rag/answer.py` |
| refusal rate | refused questions / all questions | `evaluate.py` |
| gold in evidence | at least one judged-relevant document among the numbered evidence | `evaluate.py` |

Two choices that change the number, so they are stated everywhere:

* Citation precision has **two denominators**. "Answered only" asks: when it
  answered, was it right? "Refusals as zero" asks: what does a user get per
  question? They differ by 7.5 points on SciFact.
* A citation is only counted when the answer text contains its `[n]` marker. An
  answer with no marker contributes nothing — but it is not scored as a false
  citation either.

## 3. Frozen configuration

The writer and the thresholds are frozen for this evaluation:

| Setting | Value |
|---|---|
| writer | top-ranked passage, up to 3 sentences in that passage's word order |
| mode | hybrid (BM25 + dense, RRF) |
| k | 20 |
| evidence passages | 6 |
| evidence char budget | 6000 |
| minimum coverage | 0.5 |

Nothing in this document tunes these values. The dev/test split measures
stability, not the effect of a fitted parameter.

## 4. The four numbers that look inconsistent

Four citation-precision values appear in the project history: 0.625, 0.495,
0.587 and 0.465.

| Value | State | Definition | Reproduced? |
|---|---|---|---|
| 0.625 | current writer | answered only, 264 answers | yes, exactly |
| 0.495 | old spread writer | answered only, 264 answers | yes, 0.4949 |
| 0.550 | current writer | all 300 queries, refusals as zero | yes |
| 0.436 | old spread writer | all 300 queries, refusals as zero | yes |
| 0.587 / 0.465 | earlier "paired re-run" | not recorded | **no** |

The 0.625 / 0.495 pair is the writer change on a fixed denominator: same
retrieval, same 300 queries, same refusals, only the sentence-selection rule
changed. That is the comparison the commit `4f50160` was built on, and it
reproduces to the fourth decimal.

The 0.587 / 0.465 pair came from an earlier paired run whose record was not kept
with its definition. The analysis run cannot reproduce it under either
documented denominator (0.625 / 0.495 answered-only, 0.550 / 0.436 with refusals
as zero). The earlier text explained it as "the paired run counted every query",
but counting every query gives 0.550, not 0.587. **The reproducible numbers are
the ones quoted now**; 0.587 and 0.465 are retired and replaced by the paired
bootstrap below, which keeps the same queries for both rules and states the
denominator.

## 5. Split and confidence intervals

150 queries are used as dev, 150 as test: query ids shuffled with
`random.Random(42)`, first half dev, rest test. Nothing is tuned on dev, so this
is a stability check.

| Split | n | refused | citation precision (answered) | 95 % CI | precision (all queries) | gold in evidence |
|---|---|---|---|---|---|---|
| dev | 150 | 19 | 0.618 | 0.534 – 0.702 | 0.540 | 0.700 |
| test | 150 | 17 | 0.632 | 0.545 – 0.707 | 0.560 | 0.760 |
| all | 300 | 36 | 0.625 | 0.566 – 0.684 | 0.550 | 0.730 |

Other intervals on all 300 queries: refusal rate 0.120 (0.083 – 0.160), mean
coverage 0.6975 (0.676 – 0.719). Bootstrap: 2000 resamples, percentile method,
seed 42.

Reading: dev and test agree within their intervals, so the headline number is not
an artefact of query order. The interval is about ±6 points wide at n = 300, which
is the honest noise level of this measurement — a difference smaller than that,
on this corpus, is not a result.

## 6. Is the writer change real?

Paired bootstrap over the same queries: per-query citation precision (refused or
uncited answer = 0) for the current rule minus the old spread rule.

| Split | mean delta | 95 % CI | wins / losses / ties |
|---|---|---|---|
| dev | +0.130 | +0.082 – +0.177 | 44 / 10 / 96 |
| test | +0.099 | +0.053 – +0.144 | 39 / 11 / 100 |
| all | +0.114 | +0.082 – +0.148 | 83 / 21 / 196 |

The interval excludes zero on both halves, and the gain is not from a few
queries: 83 queries improve, 21 get worse. This is why the top-passage rule is
the default.

## 7. Why a query was refused

Every refusal gets one cause, assigned at the first place a judged-relevant
document was lost:

* **retrieval miss** — no judged-relevant document in the top 20 hits.
* **ranking miss** — a relevant document was retrieved but dropped from the
  evidence window (duplicate filter or the 6 000-character budget).
* **threshold error** — a relevant document was in the evidence, yet coverage
  fell below 0.5, so the system refused a question it could answer.
* **no qrels** — the query has no judged-relevant document (none on SciFact).

| Refusals (36) | | Answered but no relevant evidence (62) | |
|---|---|---|---|
| threshold error | 17 | ranking miss | 37 |
| ranking miss | 11 | retrieval miss | 25 |
| retrieval miss | 8 | | |

So 47 % of refusals (17 of 36) were avoidable: the right passage was in front of
the writer and the coverage check threw it away. Do not read that as "lower the
threshold" — nothing was tuned to find it, and a lower threshold would also answer
the 19 refusals where no relevant document was present.

For the 62 answers without a relevant document, retrieval is the bigger problem
than the evidence window: 25 of them never had a relevant document in the top 20.

## 8. Measured limitation: word forms

Coverage compares whole words, so `reduce` does not match `reduces`. This is a
measured limitation, not a fixed bug: the writer and the threshold stay frozen as
requested, and any change here needs a fresh evaluation on unseen queries.

Size of the gap on SciFact (300 queries):

| matcher | mean coverage | refusals | citation precision (answered) | citation precision (all queries) |
|---|---|---|---|---|
| whole-word (current) | 0.6975 | 36 | 0.625 | 0.550 |
| six-character prefix | 0.7698 | 19 | not measured | not measured |
| Snowball English stemmer | 0.7648 | 21 | 0.606 | 0.563 |

The prefix row is a loose stand-in and an upper bound on the coverage effect; it
is not used by the service and was not run through the full answer eval.
`benchmarks/evaluate_stemming.py` runs the real test: it replays the same
queries and evidence with the standard English Snowball stemmer on both sides of
the coverage comparison and reuses the dev/test split from
`results/scifact/answer_eval_split.json` (`results/scifact/coverage_stemming.json`).

Stemming would answer 16 of the 36 refusals (44 %) and lift mean coverage by
0.067. It also lowers citation precision on answered queries from 0.625 to 0.606,
because the 16 newly answered queries average 0.3125 citation precision: only 7
of them have a judged-relevant document in the evidence, 11 cite no relevant
passage, and 5 cite one. On the held-out test half the paired all-query
difference is +0.027 (95 % CI +0.007 to +0.053), but answered precision there
slips from 0.6316 to 0.6286.

The pre-stated rule was fewer refusals with no fall in citation precision, so the
matcher stays whole-word by default. A stricter mixed rule (answer when whole-word
coverage reaches 0.5, or stem coverage reaches a higher bar from 0.55 to 0.8) was
replayed on the same rows: none keeps answered precision at 0.625 on either half.
Stem matching is available as `NEURALSEARCH_ANSWER_MATCH=stem` for a deployment
that prefers fewer refusals, and a whole-word refusal that stem matching would
have answered now says so in its `notes`. The visible cost stays: the demo UI's default question,
*"does aspirin reduce the risk of heart attack"*, is refused at 40 % coverage
because the evidence says "reduces". The gap also explains why a user sees
coverage that looks high next to a refusal: the 36 refused queries average 0.365
coverage, but 17 of them sit just under the line on exact word forms only.

## 9. Limits

* One dataset (SciFact, 5 183 documents, 300 test queries). No FiQA numbers: dense
  encoding is not feasible on this CPU, and that stays documented as a gap.
* Hybrid retrieval only. BM25, dense and graph modes have no answer-level numbers.
* Retrieval judgments stand in for answer correctness. A citation can be judged
  relevant and still not answer the question; this evaluation cannot see that.
* Refusal causes are assigned by the first loss point, so one query is counted
  once even if several things went wrong.

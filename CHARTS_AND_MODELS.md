# Reading Sutram’s evidence charts and improving the review queue

This review covers the analytics exports and the chart commands in the web and desktop investigation workspaces on `feat/console-ui-rebuild`. Both use the same renderer. The changes apply when a chart or report is generated. The separate case diary and narrative case report serve a different purpose. [Chart code](src/aml/visuals.py) · [Analytics exports](src/aml/report.py) · [Dashboard chart commands](src/aml/service.py)

## How to read the new charts

| Analyst’s question | What changed | How to interpret it |
|---|---|---|
| Who should I review first? | The old chart counted explanation sentences. A generic fallback sentence could give someone a bar of one. The new horizontal bars show the combined score beside the name and entity ID. | Up to ten positive-score entries appear in review order. A score of 0.8 is a ranking signal. Estimating an 80% probability would require separate calibration against outcomes. |
| What connects these two entities? | A network line could combine observed interactions, timing matches and shared identifiers. Each row now names both entities and gives each kind of evidence its own count. | Direct records count either orientation of the pair. A follow-up counts a bank row once if a call or post with the same actor and counterparty occurred within the configured window, including the same instant. It is already included in direct records. Shared sites and other resolved counterparties count distinct values across the case. A shared site alone supplies no evidence of a meeting. |
| Where is activity recorded? | Tower and branch labels previously acquired synthetic coordinates. Horizontal bars now rank the original location labels and disclose missing coverage. | Each bar counts normalized records bearing that label. The optional HTML map displays only explicit, in-range latitude/longitude pairs. Coordinates embedded in free text, city names and opaque codes stay in the counts. |
| When did activity change? | Separate panels for bank, call and social records replace overlapping series and a total line. The same layout works for one entity. | Panels share a count scale and retain empty periods between observations. Bins are daily through a 42-day span, then weekly through 210 days, monthly below 2,192 days and yearly beyond that. Dates label period starts in UTC. Zero means zero observed records. It cannot establish inactivity during a gap in collection. |
| Which files and detectors contributed? | Tables replace the two vertical axes. Each file has its input row count and distinct resolved actors. Each detector has its peak score, count strictly above 0.60 and total scored. | Duplicate exports can contain the same rows and people. Adding file rows can exceed the deduplicated timeline count. The detector threshold is descriptive. Several detectors may flag the same entity. |

The relationship chart considers up to 12 positive-score entities and displays up to ten linked pairs. It orders pairs by direct records, then follow-ups, shared sites and shared other counterparties. The location view shows up to ten labels and the total number of labels. Those limits describe what is on screen. The HTML report includes expandable numeric tables for connections, locations and activity over time. PDF charts retain their aspect ratios, and the HTML dossiers match activity charts to the entity ID even when people share a name. [Report implementation](src/aml/report.py)

One error was upstream of the chart. Two files of the same source type each received the distinct actor count for the entire source type. The pipeline now tracks the normalized actors present in each file before deduplication and counts their resolved IDs. A regression case uses overlapping files with one and two actors and verifies that the combined timeline still has two distinct records. [Pipeline](src/aml/pipeline.py) · [Regression test](tests/test_pipeline_e2e.py)

**Example from the bundled full-overlap case, set 1.** The timeline contains 18,484 normalized records. Of those, 1,261 have no location label. T325 appears in 203 records. Omar Kim (E0096) and Omar Vargas (E0098) have four direct records, zero qualifying follow-ups, two shared site labels and four shared other counterparties. Those numbers answer different questions and should be read separately. [Sample inputs](data/datasets/full/set_1)

Separate panels and direct labels follow the UK Government Analysis Function’s guidance on displays with different scales. Readability has been checked on rendered synthetic examples. A timed comprehension test with investigators remains open. Ask readers to find the busiest site, identify whether a selected pair interacted directly and compare two sources in the same period. Record correctness and time for each task on the old and new charts, including a phone-sized viewport and a printed page. [Government chart guidance](https://analysisfunction.civilservice.gov.uk/policy-store/data-visualisation-charts/)

## A measured alternative for the review queue

Sutram’s default Borda-based fusion combines relative ranks with a bonus for a strong individual signal. I compared it with reciprocal rank fusion (RRF) using exactly the same detector output in each case. Each positive score casts a vote of `1 / (60 + rank)`. Equal scores share their average rank and missing or zero scores cast no vote. The constant of 60 was fixed across all six cases. This experiment is available as a standalone script. [Sutram fusion](src/aml/models.py) · [Experiment](scripts/compare_review_rankings.py) · [RRF reference](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion)

Each queue has ten review slots. A hit is a **distinct answer-key person** marked storyline or surprise who can be linked unambiguously through an exact account, phone or handle. Reviewing two IDs for one person earns one hit. Unmapped people remain in the recall denominator. Each case has 33 anomalous people, including 12 generated surprise cases. “Full” and “none” below are the generator’s overlap settings. The manifest records some observed overlap even in the “none” sets. [Dataset manifest](data/datasets/manifest.json)

| Dataset | Seed | Borda hits in 10 reviews | RRF hits in 10 reviews | Surprise hits, Borda / RRF |
|---|---:|---:|---:|---:|
| Full 1 | 1000 | 10 | 10 | 2 / 3 |
| Full 2 | 1100 | 10 | 10 | 4 / 4 |
| Full 3 | 1200 | 10 | 10 | 4 / 4 |
| None 1 | 1001 | 8 | 9 | 2 / 2 |
| None 2 | 1101 | 6 | 6 | 1 / 2 |
| None 3 | 1201 | 8 | 9 | 3 / 4 |

Across the three low-overlap cases, RRF recovered 24 of 99 anomalous people in 30 review slots. Borda recovered 22. Both recovered 30 of 99 in the high-overlap cases, the maximum possible with 30 slots. Two additional hits across three low-overlap cases justify a larger paired comparison. These are bundled synthetic datasets with related generation logic and no independent analyst outcomes. The application still uses its existing ranking algorithm.

## Which workflow improvements to test next

| Priority | Current limitation | Candidate experiment and decision measure |
|---|---|---|
| 1. Resolve identities before ranking | Leading-zero IDs can collapse, one person can split into several entities and an external-only payee can disappear from the resolved graph. These errors affect the queue, relationship counts and evaluation labels. | Preserve source-qualified exact IDs and external counterparties. Compare today’s fuzzy name match with a Fellegi–Sunter linkage model on ambiguous cross-source pairs. Weight agreement by how unusual the value is and send uncertain matches to review. Measure false merges, split people, unmatched coverage and resulting distinct people found in ten reviews. Sample common names and cases with one source separately. [Resolver](src/aml/entity_resolve.py) · [Outstanding evidence issues](CODE_REVIEW.md) · [Splink methodology](https://moj-analytical-services.github.io/splink/) |
| 2. Choose a ranking method by analyst workload | Borda and RRF tie on the easiest ten-slot queues. The existing learned-fusion trainer uses stratified row folds, which can put related people and generator patterns on both sides of a split. The saved forest also emits a scikit-learn version mismatch warning in this environment. | Compare Borda, RRF and the existing random forest on new seeds and the three partial-overlap modes. Separate entire cases at training, tuning and final evaluation. For live longitudinal data, reserve a later period and calculate features using only evidence available at review time. Track distinct hits at 5 and 10, missed surprise people, unresolved IDs and uncertainty across cases. Record the model version and actual fusion used on every run, including fallback. [Meta trainer](scripts/train_fusion_meta.py) · [Validation code](src/aml/fusion_meta.py) |
| 3. Improve evidence retrieval for paraphrased questions | The investigation index requires lexical overlap for keyword candidates. Analysts can describe the same event using different words or languages. Exact IDs, amounts and time filters still carry strong evidence. | Add a local multilingual E5-small passage index alongside BM25 and fuse the candidate lists. Keep case, ID and time constraints on both lists and return the original evidence IDs. Use the model’s query and passage prefixes. Evaluate on human-labelled questions, including paraphrases, language switches and exact-ID lookups. Compare correct citation in the first five results, erroneous citations, CPU latency and index size. This retrieval experiment is separate from the detector-fusion comparison above. [Index](src/aml/index.py) · [Retriever](src/aml/retrieval.py) · [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small) |
| 4. Improve anomaly detection by peer group | Activity volume and available source types vary widely. A single comparison population can give unusual scores to ordinary members of a small group. | Compare the existing Isolation Forest and Local Outlier Factor on the same entity features within source-coverage and activity-volume groups. Define minimum peer counts and show coverage when a detector must abstain. For graph modelling, first test a random forest using degree, unique counterparties and time-window features after repairing external-payee resolution. Measure review yield, per-group false positives and latency. The Elliptic study found its random forest competitive enough to beat its tested graph networks on a Bitcoin task. Sutram needs its own comparison on people and multi-source events. [Implemented models](src/aml/models.py) · [scikit-learn outlier detection](https://scikit-learn.org/stable/modules/outlier_detection.html) · [Weber et al.](https://arxiv.org/abs/1908.02591) |

## Reproducing the results

From the repository root with the development requirements installed, run the following commands. The ranking experiment uses CPU detectors and reads the bundled answer keys only for evaluation. The export command writes to the report directory configured in `config/config.yaml`.

```sh
AML_SKIP_TORCH=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/compare_review_rankings.py
python run_pipeline.py --config config/config.yaml data/datasets/full/set_1/sources
python -m pytest -q tests
```

The dashboard service generated images from six ordinary chart requests covering connections, locations, activity, detectors, people and sources. The sample export produced all four report formats.

The full suite completed with 137 passing tests, six optional skips and 55 warnings in the review environment. Regression coverage includes missing and invalid coordinates, timing direction, repeated contacts around one bank row, shared-site counts, empty calendar periods and overlapping input files. [Chart tests](tests/test_new_features.py) · [Export and file-count tests](tests/test_pipeline_e2e.py)

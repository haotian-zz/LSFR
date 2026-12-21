# Result files

Each file holds the unrounded values behind one table of the paper, or behind a group of numbers quoted in its text. To print the tables in the paper's layout and rounding, and to check them cell by cell, run:

```
python scripts/make_tables.py                    # every table; --table NAME for one, --latex for LaTeX rows
python -m pytest tests/test_paper_tables.py -q
```

## Conventions

Completeness, recovery, EM and F1 values are fractions in [0, 1]; the paper prints them as percentages. Latencies are in milliseconds. The dataset keys are `hotpotqa`, `2wiki` and `musique`.

"Development" is the official development set of each benchmark (7,405, 12,576 and 2,417 questions). "Validation" is the set of questions held out from the official training set (5,024, 5,986 and 1,924).

Systems with trained components ran with seeds 13, 42 and 87. A value with `n_seeds` equal to 3 is the unweighted mean of the three runs, and the per-seed values are stored next to it, as `em70_seed13` and so on in the CSV files and as `*_by_seed` in the JSON files. The other systems ran once. Intervals are 95% intervals from a paired bootstrap with 10,000 resamples.

The paper rounds half up, so 2.645 searches print as 2.65. `make_tables.py` rounds the same way and takes every difference, range and ratio from the unrounded values.

## Main text

`table1_main.csv` backs Table 1 and the completeness and latency figure. It has one row per system and dataset. `em70` is EM@70 on the development set. `latency_ms` is the mean full-request latency over the 200 timing questions of that dataset, averaged over `latency_n_blocks` timing runs (three per seed). For the three LLM agents the means of the three runs are in `latency_rep1_ms` to `latency_rep3_ms`; for the other systems the latency is stored to four decimals. The DTO column is not stored. `make_tables.py` computes it from this file, together with the leave-one-system-out range and the linear-latency variant.

`table2_ablation.json` backs Table 2: EM@70 of each second-pass rule with BGE on the development sets. The selector, the EfficientRAG constructor and full LSFR have three seeds and the other rows one. The rows without the calibrator also carry `pr20_partial` and `pr20_zero`. The selector and the EfficientRAG constructor carry `em70_seed_std`, the standard deviation over seeds that the appendix quotes.

`table3_states.json` backs Table 3: PR@20 on partial-state and zero-state questions and the number of development questions in each state, for BGE and MPNet. LSFR has three seeds and Top-70 one.

`table4_downstream.json` backs Table 4: EM@10 and answer F1 on the development sets for four systems. It is a subset of `appendix_downstream_full.json`.

## Appendix

`appendix_controls.csv` backs the retrieval-controls table: for each retriever, the completeness of the first 50 documents (`c0_complete`), of Top-70 and of the two-pass system on the development sets.

`appendix_contrasts.json` backs the paired-contrast table: differences in EM@70 with BGE on the development sets, with their interval. `bonferroni_family_size` gives the number of contrasts the interval was corrected for; 1 means an unadjusted 95% interval.

`appendix_calibration.json` backs the table of calibrator training variants: EM@70 with BGE on the development sets, three seeds per row. The row `Seed-42 selector, no F_Delta` is the single-seed reference in the caption. The two `Positives` rows are stored with six decimals.

`appendix_downstream_full.json` backs the full downstream table: EM@10, answer EM and answer F1 on the development sets, with the top 10 documents after reranking and two slots reserved for the second pass. LSFR, the EfficientRAG rows and the supporting-fact selector have three seeds.

`appendix_downstream_states.json` backs the table of answer-F1 differences between LSFR (BGE) and Top-70 by first-pass state. It also holds the two complete-state contrasts against the first 50 documents that the text quotes.

`appendix_transfer_datasets.json` backs the table of selector transfer between datasets: EM@70 with BGE on each target development set, for a selector trained on each dataset, with and without the calibrator (three seeds), and for MMR. `retention_of_gain_over_mmr` and `minus_native` hold the shares and gaps quoted in the text.

`appendix_sensitivity.json` backs the sensitivity table: EM@70 on the validation questions with BGE and the seed-42 selector, as `L` and `K_doc` vary. It also holds the calibrator gain at each `L`, Top-70 on the validation questions, EM at other (K0, K1) splits without the calibrator, and the feedback-construction time for each `K_doc` in milliseconds.

`appendix_budget.json` backs the budget table: for each (K0, K1), the completeness of LSFR (BGE, three seeds) and of one-pass retrieval with the same number of documents on the development sets, their difference with its interval, and the one-pass depth that matches LSFR. The file has twelve budgets per dataset and the paper prints six. When no depth up to 540 matches, `one_pass_depth_to_match` is null and `one_pass_depth_exceeds` is 540.

`appendix_native_agents.json` backs the table of native stopping policies: one run of each agent on the 200 timing questions per dataset, with native completeness, the mean number of documents kept and searches issued, the share of questions that reached the cap of eight searches, and two-pass EM@70 on the same questions.

`appendix_native_f1.json` backs the table of answer F1 on the 200 timing questions per dataset. LSFR (BGE) has three seeds and the other rows one.

`text_numbers.json` holds the numbers that the text quotes and no table shows: corpus and split sizes, the share of HotpotQA questions on which EfficientRAG falls back to the question (stored as the paper states it, about 15%), sentence-label statistics, attributes of the selected sentences, transfer between encoders, the MPNet selector with and without the calibrator, feedback-construction time (ms), peak GPU memory (bytes), training time (GPU hours), EM@70 with the indexes on GPU and on CPU, question-to-answer latency (ms), and the MuSiQue downstream results by hop count. `python scripts/make_tables.py --table text_numbers` prints each one as the text states it.

## Compared systems

The rows of ANCE-PRF, ColBERT-PRF, EfficientRAG, IRCoT, Search-R1 and ReSearch, the Top-70 controls of their retrievers and the EfficientRAG constructor are the values measured for the paper. The code that ran them is not part of this package. The paper's appendix gives their settings; they ran with the code and checkpoints listed here. Licenses are those stated by each source in December 2026: the license file of a repository, or the license field of a model page.

| System | Code | Revision | License |
|---|---|---|---|
| ANCE-PRF | https://github.com/yuhongqian/ANCE-PRF | commit `2b5ba0ebeb1fa0fa8c9e42bd497703b469f3d125` | no license file |
| ColBERT-PRF | https://github.com/terrierteam/pyterrier_colbert | commit `c64a29535c1900b09ca7524712f9f063ab5242e2` | no license file |
| ColBERT | https://github.com/cmacdonald/ColBERT | tag `v0.2` | MIT |
| EfficientRAG | https://github.com/NIL-zhuang/EfficientRAG-official | commit `47c38cf88a35a18aa3f1864836acd5cffb314992` | MIT |
| IRCoT | https://github.com/StonyBrookNLP/ircot | commit `3c1820f698eea5eeddb4fba3c56b64c961e063e4` | Apache-2.0 |
| Search-R1 | https://github.com/PeterGriffinJin/Search-R1 | commit `598e61bd1d36895726d28a8d06b3a15bed19f5d3` | Apache-2.0 |
| ReSearch | https://github.com/Agent-RL/ReCall, branch `re-search` | commit `4bdb872b7187ec6c19337251f57f9614ba7ce5ab` | MIT |
| BM25 | `docker.elastic.co/elasticsearch/elasticsearch:8.15.0` | 8.15.0 | Elastic License 2.0 or SSPL |

| Checkpoint | Revision | License | Role |
|---|---|---|---|
| `sentence-transformers/msmarco-roberta-base-ance-firstp` | `ff271583209552b908399e7059ac79a2d88dccc3` | Apache-2.0 | ANCE encoder |
| `colbert_model_checkpoint.zip` from https://www.dcs.gla.ac.uk/~craigm/ecir2021-tutorial/ | SHA-256 `bbc11ea986c3dcde872bb861da411851a7e6306713895a8e47efaec9875f6a01` (`colbert.dnn`: `c66692313c79b60ef6b87fd302730d1070c8bd790072ac8d6d90238c78366e58`) | none stated | ColBERT and ColBERT-PRF |
| `facebook/contriever-msmarco` | `abe8c1493371369031bcb1e02acb754cf4e162fa` | none on the model page; the source repository https://github.com/facebookresearch/contriever is CC BY-NC 4.0 | Retriever of EfficientRAG |
| `microsoft/deberta-v3-large` | `64a8c8eab3e352a784c658aef62be1662607476f` | MIT | Base of the EfficientRAG labeler and filter |
| `google/flan-t5-xxl` | `ae7c9136adc7555eeccc78cdd960dfd60fb346ce` | Apache-2.0 | IRCoT reader |
| `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo` | `713cbe32f48a45a855da9cd09a0d980c2e3166e6` | none on the model page (Qwen2.5-7B, its base, is Apache-2.0) | Search-R1 agent |
| `agentrl/ReSearch-Qwen-7B-Instruct` | `f0787566dce64b1363746137aca5dd432ac48b9e` | MIT | ReSearch agent |
| `intfloat/e5-base-v2` | `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` | MIT | Retriever of Search-R1 and ReSearch, and the E5 Top-70 control |

The EfficientRAG labeler and filter were trained from the synthetic data its authors released (`EfficientRAG.zip`, linked from the README of their repository), and IRCoT read the few-shot prompt files of its repository at the commit above.


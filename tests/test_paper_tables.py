"""Check scripts/make_tables.py against the values reported for the released runs.

The expected values below are written as the tables show them: one string per table cell, in
the paper's layout and rounding, and one string per number quoted in the running text. The
tests regenerate the tables from results/ and compare cell by cell. They also recompute the
DTO column and check that the files in results/ agree with each other.

    python -m pytest tests/test_paper_tables.py -q
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

_spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
mt = importlib.util.module_from_spec(_spec)
sys.modules["make_tables"] = mt
_spec.loader.exec_module(mt)

DATASETS = ("hotpotqa", "2wiki", "musique")

# --------------------------------------------------------------------------- tables
# Table 1: retriever, EM@70 on HotpotQA / 2Wiki / MuSiQue, latency (ms) on the same, DTO.
TABLE1 = {
    "ANCE-PRF": ["ANCE", "53.81", "48.61", "21.80", "21.7", "21.0", "18.5", "0.419"],
    "ColBERT-PRF": ["ColBERT", "60.57", "42.41", "26.73", "774.5", "763.1", "704.5", "0.602"],
    "EfficientRAG": ["Contriever", "81.65", "62.18", "49.86", "344.1", "365.5", "345.7", "0.447"],
    "IRCoT": ["BM25", "76.69", "53.94", "27.55", "9031.9", "8580.0", "9261.2", "0.793"],
    "Search-R1": ["E5", "84.58", "70.77", "46.13", "2706.6", "2446.6", "2622.4", "0.629"],
    "ReSearch": ["E5", "77.16", "68.06", "41.70", "3438.9", "3397.7", "3596.1", "0.669"],
    "Top-70 (MPNet)": ["MPNet", "44.04", "27.51", "20.52", "16.2", "13.4", "9.3", "0.490"],
    "LSFR (MPNet)": ["MPNet", "60.35", "46.82", "29.90", "41.4", "37.8", "27.8", "0.403"],
    "Top-70 (BGE)": ["BGE", "76.43", "46.00", "36.20", "14.8", "12.4", "7.9", "0.333"],
    "LSFR (BGE)": ["BGE", "87.43", "71.06", "43.55", "41.9", "39.4", "28.3", "0.268"],
}

# Table 2: EM@70 on HotpotQA / 2Wiki / MuSiQue.
TABLE2 = {
    "Top-70": ["76.43", "46.00", "36.20"],
    "Lead sentences": ["80.03", "54.68", "39.55"],
    "MMR": ["80.38", "55.14", "40.67"],
    "Cross-encoder": ["84.21", "62.96", "42.41"],
    "EfficientRAG constructor": ["85.80", "63.69", "48.90"],
    "Selector (ours)": ["86.20", "66.00", "42.90"],
    "Full LSFR (selector + F_Delta)": ["87.43", "71.06", "43.55"],
}

# Table 3: PR@20 Partial / Zero on HotpotQA, 2Wiki, MuSiQue, then the number of questions.
TABLE3 = {
    "BGE / Top-70": ["10.9", "7.7", "3.2", "14.3", "8.6", "6.7"],
    "BGE / LSFR": ["54.4", "14.5", "56.4", "12.8", "21.8", "5.5"],
    "MPNet / Top-70": ["6.5", "7.3", "4.5", "6.5", "5.8", "8.1"],
    "MPNet / LSFR": ["39.3", "20.6", "35.5", "39.7", "20.9", "16.8"],
    "BGE / questions": ["1,866", "84", "6,928", "56", "1,500", "137"],
    "MPNet / questions": ["3,579", "799", "7,812", "1,609", "1,606", "381"],
}

# Table 4: EM@10 / F1 on HotpotQA, 2Wiki, MuSiQue.
TABLE4 = {
    "Top-70 (BGE)": ["70.38", "57.34", "38.73", "40.76", "20.15", "25.34"],
    "LSFR (BGE)": ["77.74", "60.57", "46.32", "44.78", "22.30", "26.53"],
    "EfficientRAG": ["75.47", "60.17", "42.99", "42.65", "23.49", "26.89"],
    "Search-R1": ["76.73", "61.59", "49.66", "45.85", "22.59", "25.18"],
}

# Appendix, retrieval controls: C0, Top-70, two-pass (gain) on HotpotQA, 2Wiki, MuSiQue.
CONTROLS = {
    "ANCE / ANCE-PRF": ["30.55", "32.80", "53.81 (+21.00)", "25.70", "27.77", "48.61 (+20.84)", "14.77", "16.92", "21.80 (+4.88)"],
    "ColBERT / ColBERT-PRF": ["57.18", "59.99", "60.57 (+0.58)", "37.82", "39.91", "42.41 (+2.50)", "22.51", "25.24", "26.73 (+1.49)"],
    "Contriever / EfficientRAG": ["62.42", "65.08", "81.65 (+16.57)", "43.63", "45.36", "62.18 (+16.83)", "32.52", "36.41", "49.86 (+13.45)"],
    "BM25 / IRCoT": ["63.28", "66.35", "76.69 (+10.34)", "35.81", "36.85", "53.94 (+17.09)", "17.67", "20.40", "27.55 (+7.16)"],
    "E5 / Search-R1": ["55.21", "74.88", "84.58 (+9.70)", "27.62", "45.87", "70.77 (+24.90)", "19.40", "31.28", "46.13 (+14.85)"],
    "E5 / ReSearch": ["20.65", "74.88", "77.16 (+2.28)", "18.41", "45.87", "68.06 (+22.19)", "9.97", "31.28", "41.70 (+10.43)"],
    "MPNet / LSFR": ["40.88", "44.04", "60.35 (+16.31)", "25.09", "27.51", "46.82 (+19.31)", "17.79", "20.52", "29.90 (+9.38)"],
    "BGE / LSFR": ["73.67", "76.43", "87.43 (+10.99)", "44.47", "46.00", "71.06 (+25.06)", "32.27", "36.20", "43.55 (+7.35)"],
}

# Appendix, paired contrasts: difference [interval] on HotpotQA, 2Wiki, MuSiQue.
CONTRASTS = {
    "Selector - MMR": ["+5.82 [+4.43, +7.67]", "+10.86 [+9.33, +12.71]", "+2.23 [+0.53, +4.04]"],
    "Selector - Cross-encoder": ["+1.99 [+1.08, +3.31]", "+3.04 [+2.46, +3.72]", "+0.50 [-1.15, +2.17]"],
    "Selector - Supporting-fact selector": ["+1.35 [+0.76, +2.15]", "+1.38 [+0.98, +1.80]", "--"],
    "Selector - EfficientRAG constructor": ["+0.40 [-0.21, +1.15]", "+2.31 [-3.28, +7.92]", "-6.00 [-8.41, -3.63]"],
    "Calibrator positives M_q - G_q": ["+0.06 [-0.24, +0.37]", "+0.13 [-0.21, +0.43]", "-0.14 [-0.77, +0.42]"],
}

# Appendix, calibrator training variants: EM@70 on HotpotQA / 2Wiki / MuSiQue.
CALIBRATION = {
    "Selector, no F_Delta": ["86.20", "66.00", "42.90"],
    "Positives G_q": ["87.25", "70.74", "43.59"],
    "Positives M_q": ["87.31", "70.87", "43.46"],
    "With C0', EM@12": ["87.27", "71.10", "43.55"],
    "LSFR": ["87.43", "71.06", "43.55"],
}

# Appendix, full downstream table: EM@10, answer EM, F1 on HotpotQA, 2Wiki, MuSiQue.
DOWNSTREAM_FULL = {
    "First 50 documents (BGE)": ["69.83", "45.05", "57.39", "39.32", "35.38", "41.10", "20.60", "15.31", "25.31"],
    "Top-70 (BGE)": ["70.38", "45.12", "57.34", "38.73", "35.15", "40.76", "20.15", "14.94", "25.34"],
    "Cross-encoder (BGE)": ["75.52", "47.02", "59.63", "45.39", "37.57", "43.94", "21.43", "15.89", "26.32"],
    "Supporting-fact selector (BGE)": ["76.50", "47.54", "60.18", "46.43", "38.17", "44.55", "--", "--", "--"],
    "EfficientRAG constructor (BGE)": ["76.71", "47.76", "60.41", "43.15", "36.60", "42.59", "22.42", "16.04", "26.42"],
    "LSFR (BGE)": ["77.74", "47.86", "60.57", "46.32", "38.34", "44.78", "22.30", "15.93", "26.53"],
    "Top-70 (MPNet)": ["42.59", "37.93", "49.17", "23.45", "30.09", "35.43", "13.12", "14.11", "23.85"],
    "LSFR (MPNet)": ["55.81", "42.19", "53.90", "34.69", "33.15", "38.88", "16.99", "15.40", "25.59"],
    "EfficientRAG": ["75.47", "47.42", "60.17", "42.99", "36.59", "42.65", "23.49", "16.20", "26.89"],
    "Search-R1": ["76.73", "48.60", "61.59", "49.66", "38.73", "45.85", "22.59", "15.27", "25.18"],
}

# Appendix, downstream F1 by first-pass state: n, F1 difference [interval].
DOWNSTREAM_STATES = {
    "HotpotQA / Complete": ["5,455", "+0.28 [-0.29, +0.76]"],
    "HotpotQA / Partial": ["1,866", "+11.96 [+10.43, +13.78]"],
    "HotpotQA / Zero": ["84", "+0.74 [-5.19, +5.12]"],
    "2Wiki / Complete": ["5,592", "+0.70 [+0.13, +1.25]"],
    "2Wiki / Partial": ["6,928", "+6.74 [+5.99, +8.25]"],
    "2Wiki / Zero": ["56", "-1.48 [-5.90, +0.60]"],
    "MuSiQue / Complete": ["780", "-0.15 [-2.04, +1.73]"],
    "MuSiQue / Partial": ["1,500", "+1.94 [+0.80, +3.26]"],
    "MuSiQue / Zero": ["137", "+0.64 [-1.62, +2.66]"],
}

# Appendix, transfer between datasets: EM@70 on the target HotpotQA / 2Wiki / MuSiQue.
TRANSFER = {
    "MMR (no training)": ["80.38", "55.14", "40.67"],
    "HotpotQA (no F_Delta)": ["86.20", "62.94", "42.97"],
    "2Wiki (no F_Delta)": ["84.11", "66.00", "42.30"],
    "MuSiQue (no F_Delta)": ["83.34", "61.96", "42.90"],
    "HotpotQA (F_Delta)": ["87.43", "64.82", "43.39"],
    "2Wiki (F_Delta)": ["84.47", "71.06", "42.63"],
    "MuSiQue (F_Delta)": ["83.60", "62.07", "43.55"],
}

# Appendix, sensitivity: L = 1, 2, 3 with F_Delta; L = 1, 2, 3 without; K_doc = 8, 16, 32, 50.
SENSITIVITY = {
    "HotpotQA": ["88.48", "87.94", "86.74", "87.78", "86.43", "85.07", "84.77", "85.07", "85.29", "85.27"],
    "2Wiki": ["95.01", "94.95", "94.52", "93.75", "92.85", "92.01", "92.10", "92.01", "92.05", "92.06"],
    "MuSiQue": ["48.44", "47.45", "47.45", "47.30", "45.84", "46.57", "46.15", "46.57", "46.15", "45.95"],
}

# Appendix, budget: (K0, K1) = (50,5) (50,10) (50,20) (50,40) (20,20) (100,20).
BUDGET = {
    "HotpotQA / LSFR": ["83.72", "85.73", "87.43", "89.03", "83.95", "89.99"],
    "HotpotQA / One pass": ["74.46", "75.18", "76.43", "78.28", "71.87", "80.39"],
    "HotpotQA / Depth": ["203", "285", "365", "496", "214", ">540"],
    "2Wiki / LSFR": ["64.67", "68.01", "71.06", "73.69", "69.31", "72.26"],
    "2Wiki / One pass": ["44.90", "45.28", "46.00", "47.11", "43.39", "48.53"],
    "2Wiki / Depth": [">540", ">540", ">540", ">540", ">540", ">540"],
    "MuSiQue / LSFR": ["39.26", "41.07", "43.55", "47.10", "36.16", "49.69"],
    "MuSiQue / One pass": ["33.31", "34.38", "36.20", "38.39", "29.83", "41.54"],
    "MuSiQue / Depth": ["99", "117", "143", "193", "70", "262"],
}

# Appendix, native stopping policies: native completeness, documents, searches, two-pass.
NATIVE_AGENTS = {
    "Search-R1 / HotpotQA": ["74.0", "5.8", "2.65", "84.5"],
    "Search-R1 / 2Wiki": ["83.5", "7.4", "3.10", "71.0"],
    "Search-R1 / MuSiQue": ["43.5", "7.4", "3.21", "46.5"],
    "ReSearch / HotpotQA": ["69.5", "10.4", "2.59", "73.0"],
    "ReSearch / 2Wiki": ["87.5", "12.7", "3.14", "69.0"],
    "ReSearch / MuSiQue": ["43.0", "12.6", "3.22", "38.0"],
    "IRCoT / HotpotQA": ["54.0", "13.2", "7.02", "78.0"],
    "IRCoT / 2Wiki": ["51.5", "13.3", "7.32", "57.0"],
    "IRCoT / MuSiQue": ["15.0", "14.7", "6.20", "24.0"],
}

# Appendix, answer F1 on the timing questions: HotpotQA / 2Wiki / MuSiQue.
NATIVE_F1 = {
    "Top-70 (BGE)": ["57.84", "40.29", "22.57"],
    "LSFR (BGE)": ["59.51", "45.61", "25.18"],
    "Search-R1, two-pass": ["65.99", "47.36", "23.35"],
    "Search-R1, native": ["65.38", "59.74", "38.64"],
    "ReSearch, native": ["66.60", "59.46", "39.25"],
}

EXPECTED_TABLES = {
    "table1_main": TABLE1,
    "table2_ablation": TABLE2,
    "table3_states": TABLE3,
    "table4_downstream": TABLE4,
    "appendix_controls": CONTROLS,
    "appendix_contrasts": CONTRASTS,
    "appendix_calibration": CALIBRATION,
    "appendix_downstream_full": DOWNSTREAM_FULL,
    "appendix_downstream_states": DOWNSTREAM_STATES,
    "appendix_transfer_datasets": TRANSFER,
    "appendix_sensitivity": SENSITIVITY,
    "appendix_budget": BUDGET,
    "appendix_native_agents": NATIVE_AGENTS,
    "appendix_native_f1": NATIVE_F1,
}

# --------------------------------------------------------------------------- numbers in the text
# Key of make_tables.text_numbers() -> the number, at the rounding of the running text.
EXPECTED_TEXT = {
    # main results
    "lsfr_bge_gain_over_top70": "7.4 to 25.1",
    "lsfr_mpnet_gain_over_top70": "9.4 to 19.3",
    "second_pass_ms_bge": "20 to 27",
    "lsfr_bge_minus_searchr1_hotpotqa": "2.8",
    "efficientrag_minus_lsfr_bge_musique": "6.3",
    "searchr1_minus_lsfr_bge_musique": "2.6",
    "searchr1_latency_s": "2.4 to 2.7",
    "speedup_over_efficientrag": "8 to 12",
    "speedup_over_agents": "62 to 327",
    "dto_lowest_system": "LSFR (BGE)",
    "dto_leave_one_out_lsfr_bge": "0.263 to 0.279",
    "dto_leave_one_out_lsfr_bge_always_lowest": "True",
    "dto_linear_latency_lsfr_bge": "0.231",
    "dto_linear_latency_efficientrag": "0.252",
    # components
    "lead_and_mmr_gain_over_top70": "3 to 9",
    "selector_minus_cross_encoder_hotpotqa_2wiki": "2.0, 3.0",
    "f_delta_gain_bge": "1.2, 5.1, 0.6",
    "em70_seed_std_2wiki_constructor_vs_selector": "7.76 vs 0.20",
    "pr20_partial_selector_no_f_delta": "49.5, 44.9, 20.7",
    "pr20_partial_mmr": "26.5, 23.0, 16.2",
    "seed42_selector_no_f_delta_em70": "86.21, 66.13, 42.99",
    "calibrator_positives_max_abs_diff": "0.14",
    "c0_prime_recipe_max_abs_diff_to_lsfr": "0.16",
    "f_delta_gain_mpnet": "4.7, 8.9, 0.7",
    # evidence states
    "pr20_partial_lsfr_pct": "21 to 56",
    "pr20_partial_top70_pct": "3 to 11",
    "pr20_zero_mpnet_lsfr_over_top70": "2 to 6",
    "bge_zero_state_max_questions": "137",
    "bge_2wiki_partial_questions": "6,928",
    # downstream
    "downstream_em10_gain_bge": "7.4, 7.6, 2.2",
    "downstream_f1_gain_bge": "3.2, 4.0, 1.2",
    "downstream_f1_max_gap_to_best_two_pass": "1.1",
    "downstream_em10_gain_mpnet": "13.2, 11.2, 3.9",
    "downstream_f1_gain_mpnet": "4.7, 3.4, 1.7",
    "downstream_em10_lsfr_minus_cross_encoder": "0.9 to 2.2",
    "downstream_f1_lsfr_minus_cross_encoder": "0.2 to 0.9",
    "downstream_lsfr_minus_supporting_fact_hotpotqa": "1.2 EM@10, 0.4 F1",
    "downstream_lsfr_minus_constructor_2wiki": "3.2 EM@10, 2.2 F1",
    "downstream_f1_gain_partial_range": "+1.9 to +12.0",
    "downstream_f1_gain_complete_2wiki": "+0.70",
    "complete_state_em10_drop_vs_first50": "2.0, 3.0, 5.9",
    "complete_state_f1_drop_vs_first50_hotpotqa": "0.8",
    "musique_2hop_gain_em10_f1_n": "+3.3 / +2.2 (1,252)",
    "musique_3hop_gain_em10_f1_n": "+1.2 / +0.3 (760)",
    "musique_4hop_gain_em10_f1_n": "+0.4 / -0.2 (405)",
    "top70_bge_question_to_answer_ms": "276, 353, 318",
    # setup
    "corpus_documents": "509,115, 384,778, 101,962",
    "hotpotqa_index_sentences": "1,891,753",
    "train_validation_questions": "45,219/5,024, 53,888/5,986, 18,014/1,924",
    "development_questions": "7,405, 12,576, 2,417",
    "gold_documents_shared_with_development": "0",
    "efficientrag_fallback_pct_hotpotqa": "12.0",
    "gpu_vs_cpu_index_em70_max_abs_diff": "0.03",
    "feedback_construction_ms_lsfr_bge": "19 to 22",
    "feedback_construction_ms_ance_prf": "10",
    "feedback_construction_ms_efficientrag": "337 to 360",
    "feedback_construction_ms_colbert_prf": "533 to 568",
    "feedback_construction_s_agents": "1.3 to 9.2",
    "second_search_ms_lsfr_bge": "1 to 8",
    "gpu_memory_gib_lsfr_bge": "9.27",
    "gpu_memory_gib_top70_bge": "9.21",
    "gpu_memory_gib_searchr1_research": "16.8 to 16.9",
    "gpu_memory_gib_ircot": "44.2",
    "bge_training_gpu_hours_total": "24.4",
    "bge_training_gpu_hours_teacher": "18.6",
    # sentence labels, selected sentences and transfer
    "label_positive_rate_pct": "8.9, 3.4, 6.5",
    "label_question_coverage_pct": "85, 87, 64",
    "label_cohen_kappa_bge_vs_mpnet": "0.34, 0.35, 0.24",
    "selected_from_gold_document_pct_selector": "59, 80, 50",
    "selected_from_gold_document_pct_cross_encoder": "49, 67, 45",
    "selected_from_gold_document_pct_mmr": "30, 33, 26",
    "selected_names_missing_title_pct_selector_hotpotqa_2wiki": "22, 30",
    "selected_names_missing_title_pct_cross_encoder_hotpotqa_2wiki": "22, 30",
    "encoder_transfer_settings_above_mmr": "5 of 6",
    "encoder_transfer_retention_pct": "53 to 93",
    "encoder_transfer_behind_native": "0.2 to 3.9",
    "dataset_transfer_all_above_mmr": "True",
    "dataset_transfer_retention_pct_hotpotqa_2wiki": "51 to 72",
    "dataset_transfer_behind_native_hotpotqa_2wiki": "2.1 to 4.0",
    "dataset_transfer_max_abs_diff_musique": "0.6",
    "dataset_transfer_calibrator_gain": "+0.1 to +1.9",
    "dataset_transfer_gap_to_full_model_hotpotqa_2wiki": "3.0 to 9.0",
    # sensitivity and budget
    "top70_2wiki_validation_vs_development": "80.8 vs 46.0",
    "f_delta_gain_by_L_validation": "+0.7 to +2.5",
    "L1_minus_L3_validation": "0.5 to 1.7",
    "k_doc_max_em70_change": "0.6",
    "k_doc_50_over_16_feedback_time": "2.0 to 2.2",
    "budget_gain_over_one_pass": "6.0 to 26.6",
    "one_pass_depth_to_match_50_20": "365, >540, 143",
    "split_40_30_max_abs_diff_to_50_20_validation": "0.6",
    # native agents
    "native_searches_searchr1_research": "2.6 to 3.2",
    "native_documents_searchr1_research": "6 to 13",
    "native_cap_reached_max_pct_searchr1_research": "4.5",
    "native_cap_reached_pct_ircot": "68 to 88",
    "native_f1_advantage_over_lsfr_bge": "5.9 to 14.1",
    "native_agent_latency_s": "4.8 to 8.8",
}

# Statements of the form "under X": key -> exclusive upper bound.
UPPER_BOUNDS = {
    "lsfr_bge_max_latency_ms": 42.0,  # "in under 42 ms per query"
    "lsfr_bge_latency_share_of_agents_max_pct": 2.0,  # "in under 2% of their latency"
    "second_pass_share_of_question_to_answer_max_pct": 10.0,  # "less than 10% of this time"
    "lsfr_bge_question_to_answer_max_s": 0.4,  # "under 0.4 s including reranking and reading"
    "selected_names_missing_title_pct_musique_max": 9.0,  # "on MuSiQue fewer than 9% do"
}

# Per-dataset DTO (HotpotQA, 2Wiki, MuSiQue, mean) to four decimals, computed from the inputs
# at the precision of Table 1 (EM@70 to 0.01 point, latency to 0.1 ms).
DTO_REFERENCE = {
    "ANCE-PRF": ["0.3293", "0.3678", "0.5595", "0.4189"],
    "ColBERT-PRF": ["0.5178", "0.6035", "0.6858", "0.6024"],
    "EfficientRAG": ["0.3703", "0.4532", "0.5183", "0.4473"],
    "IRCoT": ["0.7261", "0.7785", "0.8732", "0.7926"],
    "Search-R1": ["0.5845", "0.6077", "0.6946", "0.6289"],
    "ReSearch": ["0.6220", "0.6476", "0.7383", "0.6693"],
    "Top-70 (MPNet)": ["0.3958", "0.5127", "0.5622", "0.4902"],
    "LSFR (MPNet)": ["0.3024", "0.3949", "0.5114", "0.4029"],
    "Top-70 (BGE)": ["0.1667", "0.3818", "0.4511", "0.3332"],
    "LSFR (BGE)": ["0.1451", "0.2398", "0.4191", "0.2680"],
}


# --------------------------------------------------------------------------- table cells
def _cell_params():
    for table, rows in EXPECTED_TABLES.items():
        for row, cells in rows.items():
            for j, expected in enumerate(cells):
                yield pytest.param(table, row, j, expected, id=f"{table}|{row}|{j}")


@pytest.fixture(scope="module")
def generated():
    return {name: mt.TABLES[name]().cells() for name in EXPECTED_TABLES}


@pytest.mark.parametrize("table,row,col,expected", list(_cell_params()))
def test_table_cell(generated, table, row, col, expected):
    assert row in generated[table], f"{table} has no row {row!r}"
    assert generated[table][row][col] == expected


@pytest.mark.parametrize("table", list(EXPECTED_TABLES))
def test_table_has_no_other_rows(generated, table):
    assert set(generated[table]) == set(EXPECTED_TABLES[table])
    assert all(len(generated[table][r]) == len(c) for r, c in EXPECTED_TABLES[table].items())


# --------------------------------------------------------------------------- text numbers
@pytest.fixture(scope="module")
def text():
    return mt.text_numbers()


@pytest.mark.parametrize("key,expected", list(EXPECTED_TEXT.items()), ids=list(EXPECTED_TEXT))
def test_text_number(text, key, expected):
    assert text[key] == expected


@pytest.mark.parametrize("key,bound", list(UPPER_BOUNDS.items()))
def test_text_upper_bound(text, key, bound):
    assert float(text[key]) < bound


def test_every_text_number_is_checked(text):
    assert set(text) == set(EXPECTED_TEXT) | set(UPPER_BOUNDS)


# --------------------------------------------------------------------------- DTO
def test_dto_reproduces_the_per_dataset_values():
    got = mt.dto(printed_inputs=True)
    assert list(got) == list(DTO_REFERENCE)
    for system, expected in DTO_REFERENCE.items():
        assert [mt.fmt(got[system][k], 4) for k in DATASETS + ("mean",)] == expected, system


def test_dto_from_unrounded_inputs_is_within_rounding_of_the_reference():
    got = mt.dto()
    for system, expected in DTO_REFERENCE.items():
        for k, e in zip(DATASETS + ("mean",), expected):
            assert abs(got[system][k] - float(e)) < 3e-4, (system, k)
        assert mt.fmt(got[system]["mean"], 3) == TABLE1[system][-1]


def test_dto_endpoints_follow_from_the_definition():
    # The fastest system of a dataset has scaled latency 0 and the slowest has 1, whatever the scaling.
    rows = mt.table1_rows()
    for log_latency in (True, False):
        got = mt.dto(rows, log_latency=log_latency)
        for ds in DATASETS:
            sel = [r for r in rows if r["dataset"] == ds]
            fast, slow = min(sel, key=lambda r: r["latency_ms"]), max(sel, key=lambda r: r["latency_ms"])
            assert got[fast["system"]][ds] == pytest.approx((1 - fast["em70"]) / math.sqrt(2), abs=1e-12)
            assert got[slow["system"]][ds] == pytest.approx(math.hypot(1 - slow["em70"], 1) / math.sqrt(2), abs=1e-12)
        assert all(0 <= v[ds] <= 1 for v in got.values() for ds in DATASETS)


def test_dto_leave_one_out_and_linear_latency():
    loo = mt.dto_leave_one_out("LSFR (BGE)")
    assert len(loo) == 9
    assert (mt.fmt(min(loo.values()), 3), mt.fmt(max(loo.values()), 3)) == ("0.263", "0.279")
    assert all(mt.dto_lowest(exclude=removed) == "LSFR (BGE)" for removed in loo)
    lin = mt.dto(log_latency=False)
    assert mt.fmt(lin["LSFR (BGE)"]["mean"], 3) == "0.231"
    assert mt.fmt(lin["EfficientRAG"]["mean"], 3) == "0.252"
    assert mt.dto_lowest(log_latency=False) == "LSFR (BGE)"


# --------------------------------------------------------------------------- rounding
@pytest.mark.parametrize("value,nd,expected", [
    (2.645, 2, "2.65"), (2.585, 2, "2.59"), (3.135, 2, "3.14"), (6.195, 2, "6.20"),
    (13.25, 1, "13.3"), (10.35, 1, "10.4"), (0.125, 2, "0.13"), (-0.004, 2, "0.00"), (-1.482, 2, "-1.48"),
])
def test_rounding_is_half_up_on_the_decimal_value(value, nd, expected):
    assert mt.fmt(value, nd) == expected


def test_signed_and_percent_formatting():
    assert mt.fmt(0.7, 2, sign=True) == "+0.70"
    assert mt.pct(0.87427, 2) == "87.43"
    assert mt.span([0.5, 0.52], 1) == "0.5"
    assert mt.span([0.019, 0.12], 1, 100, True) == "+1.9 to +12.0"


# --------------------------------------------------------------------------- consistency of results/
def _mean(xs):
    return math.fsum(xs) / len(xs)


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_stored_means_equal_the_mean_of_their_seeds():
    checked = 0
    for path in sorted(RESULTS.glob("*.json")):
        for rec in _walk(json.loads(path.read_text(encoding="utf-8"))):
            for key, by_seed in rec.items():
                if key.endswith("_by_seed") and key[: -len("_by_seed")] in rec:
                    # the two "Positives" rows of the calibration table are stored with six decimals
                    tol = 1e-6 if str(rec.get("row", "")).startswith("Positives") else 1e-12
                    assert rec[key[: -len("_by_seed")]] == pytest.approx(_mean(list(by_seed.values())), abs=tol), (path.name, key)
                    checked += 1
            if "block_means_ms" in rec and "mean_ms" in rec:
                per_seed = [_mean(v) for v in rec["block_means_ms"].values()]
                assert rec["mean_ms"] == pytest.approx(_mean(per_seed), abs=1e-9), path.name
                checked += 1
    assert checked > 100


def test_table1_means_equal_the_mean_of_their_inputs():
    with (RESULTS / "table1_main.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 30
    seeds = reps = 0
    for r in rows:
        per_seed = [float(r[f"em70_seed{s}"]) for s in (13, 42, 87) if r[f"em70_seed{s}"]]
        assert len(per_seed) in (0, 3) and (len(per_seed) == 3) == (r["n_seeds"] == "3")
        if per_seed:
            assert float(r["em70"]) == pytest.approx(_mean(per_seed), abs=1e-12)
            seeds += 1
        runs = [float(r[f"latency_rep{i}_ms"]) for i in (1, 2, 3) if r[f"latency_rep{i}_ms"]]
        assert len(runs) in (0, 3)
        if runs:
            assert float(r["latency_ms"]) == pytest.approx(_mean(runs), abs=1e-9)
            reps += 1
    assert seeds >= 12 and reps >= 9


def test_files_agree_where_they_overlap():
    same = lambda *xs: all(x == pytest.approx(xs[0], abs=1e-12) for x in xs)
    t1 = {(r["system"], r["dataset"]): r["em70"] for r in mt.table1_rows()}
    for r in mt.load_csv("appendix_controls.csv"):
        name = r["system"] if r["system"] != "LSFR" else f"LSFR ({r['retriever']})"
        assert same(float(r["two_pass_em70"]), t1[name, r["dataset"]])
        if r["system"] == "LSFR":
            assert same(float(r["top70_em70"]), t1[f"Top-70 ({r['retriever']})", r["dataset"]])
    t2 = mt.index(mt.load_json("table2_ablation.json")["records"], "system", "dataset")
    cal = mt.index(mt.load_json("appendix_calibration.json")["records"], "row", "dataset")
    tr = mt.index(mt.load_json("appendix_transfer_datasets.json")["records"], "trained_on", "target", "calibrator")
    full = mt.index(mt.load_json("appendix_downstream_full.json")["records"], "system", "dataset")
    for ds in DATASETS:
        assert same(t2["Top-70", ds]["em70"], t1["Top-70 (BGE)", ds])
        assert same(t2["Full LSFR (selector + F_Delta)", ds]["em70"], t1["LSFR (BGE)", ds], cal["LSFR", ds]["em70"], tr[ds, ds, "on"]["em70"])
        assert same(t2["Selector (ours)", ds]["em70"], cal["Selector, no F_Delta", ds]["em70"], tr[ds, ds, "off"]["em70"])
        assert same(tr[None, ds, "off"]["em70"], t2["MMR", ds]["em70"])
    for r in mt.load_json("table4_downstream.json")["records"]:
        assert all(same(r[m], full[r["system"], r["dataset"]][m]) for m in ("em10", "answer_f1"))
    states = mt.index(mt.load_json("table3_states.json")["records"], "system", "dataset")
    n_dev = {r["dataset"]: r["n_development"] for r in mt.load_json("text_numbers.json")["corpus_and_splits"]}
    for (system, ds), r in states.items():
        assert r["n_complete"] + r["n_partial"] + r["n_zero"] == n_dev[ds]
        if system.startswith("Top-70"):  # the state of C0 does not depend on the second pass
            lsfr = states[system.replace("Top-70", "LSFR"), ds]
            assert all(r[k] == lsfr[k] for k in ("n_complete", "n_partial", "n_zero"))


def test_fallback_shares_follow_from_their_counts():
    for rec in mt.load_json("text_numbers.json")["efficientrag_fallback_to_question"]:
        for seed, counts in rec["count_by_seed"].items():
            assert rec["share_by_seed"][seed] == pytest.approx(sum(counts.values()) / rec["n_questions"], abs=1e-12)


def test_results_directory_is_small_and_documented():
    files = sorted(p for p in RESULTS.iterdir() if p.is_file())
    assert sum(p.stat().st_size for p in files) < 2 * 1024 * 1024
    readme = (RESULTS / "README.md").read_text(encoding="utf-8")
    for p in files:
        if p.name != "README.md":
            assert p.suffix in (".json", ".csv")
            assert f"`{p.name}`" in readme, f"{p.name} is not described in results/README.md"


def test_command_line_prints_every_table(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_tables.py"])
    mt.main()
    out = capsys.readouterr().out
    assert all(f"{name}:" in out for name in mt.TABLES)
    monkeypatch.setattr(sys, "argv", ["make_tables.py", "--latex", "--table", "appendix_contrasts"])
    mt.main()
    latex = capsys.readouterr().out
    assert r"+0.50 [$-$1.15, +2.17] \\" in latex and latex.count("&") >= 15

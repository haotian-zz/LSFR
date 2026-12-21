#!/usr/bin/env python3
"""Regenerate every table of the paper from the files in results/.

    python scripts/make_tables.py                  # all tables, plain text
    python scripts/make_tables.py --table table1_main
    python scripts/make_tables.py --latex          # LaTeX rows instead of plain text
    python scripts/make_tables.py --list           # table names

Only the standard library is used. Values in results/ are unrounded; this script rounds
them the way the paper does (half up, on the decimal representation) and computes every
difference, range and ratio from the unrounded values. The DTO column of Table 1 is not
stored anywhere: it is computed here from results/table1_main.csv (see `dto`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATASETS = ("hotpotqa", "2wiki", "musique")
DATASET_NAMES = {"hotpotqa": "HotpotQA", "2wiki": "2Wiki", "musique": "MuSiQue"}


# --------------------------------------------------------------------------- loading
def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def index(records: list[dict], *keys: str) -> dict:
    return {tuple(r[k] for k in keys): r for r in records}


# --------------------------------------------------------------------------- rounding
def dec(x) -> Decimal:
    """Exact decimal of the shortest representation of a float (2.645 stays 2.645)."""
    return x if isinstance(x, Decimal) else Decimal(repr(x)) if isinstance(x, float) else Decimal(str(x))


def fmt(x, nd: int = 2, sign: bool = False) -> str:
    q = dec(x).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    return f"{q:+f}" if sign else f"{q:f}"


def pct(x, nd: int = 2, sign: bool = False) -> str:
    """A stored fraction as a percentage."""
    return fmt(dec(x) * 100, nd, sign)


def interval(point, lo, hi, nd: int = 2) -> str:
    return f"{pct(point, nd, True)} [{pct(lo, nd, True)}, {pct(hi, nd, True)}]"


def span(values, nd: int = 1, scale: int = 1, sign: bool = False) -> str:
    """'low to high' of the rounded extremes (a single number when they round to the same)."""
    values = [dec(v) * scale for v in values]
    lo, hi = fmt(min(values), nd, sign), fmt(max(values), nd, sign)
    return lo if lo == hi else f"{lo} to {hi}"


def thousands(n: int) -> str:
    return f"{n:,}"


# --------------------------------------------------------------------------- table container
class Table:
    def __init__(self, name: str, title: str, columns: list[str], rows: list[tuple[str, list[str] | None]]):
        self.name, self.title, self.columns, self.rows = name, title, columns, rows

    def cells(self) -> dict[str, list[str]]:
        return {label: cells for label, cells in self.rows if cells is not None}

    def text(self) -> str:
        body = [(label, cells) for label, cells in self.rows]
        widths = [max([len(self.columns[0])] + [len(l) for l, c in body if c is not None])]
        for j in range(1, len(self.columns)):
            widths.append(max([len(self.columns[j])] + [len(c[j - 1]) for _, c in body if c is not None]))
        line = "  ".join("-" * w for w in widths)
        out = [f"{self.name}: {self.title}", line,
               "  ".join([self.columns[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(self.columns[1:], widths[1:])]), line]
        for label, cells in body:
            if cells is None:
                out.append(f"[{label}]")
            else:
                out.append("  ".join([label.ljust(widths[0])] + [c.rjust(w) for c, w in zip(cells, widths[1:])]))
        out.append(line)
        return "\n".join(out)

    def latex(self) -> str:
        """LaTeX rows (no bold or underline marks; add those by hand)."""
        out = [f"% {self.name}: {self.title}", "% " + " & ".join(self.columns)]
        for label, cells in self.rows:
            if cells is None:
                out.append(rf"\multicolumn{{{len(self.columns)}}}{{l}}{{\emph{{{tex_label(label)}}}}} \\")
            else:
                out.append(" & ".join([tex_label(label)] + [tex_cell(c) for c in cells]) + r" \\")
        return "\n".join(out)


MATH = (("F_Delta", r"$F_\Delta$"), ("K_doc", r"$K_{\mathrm{doc}}$"), ("M_q", "$M_q$"), ("G_q", "$G_q$"),
        ("C0'", "$C_0'$"), ("C0", "$C_0$"), ("EM@12", r"$\mathrm{EM}@12$"))


def tex_label(s: str) -> str:
    parts = [s]
    for plain, math_ in MATH:  # keep math fragments apart so that their underscores are not escaped
        parts = [q for p in parts for q in (p if p.startswith("$") else p.replace(plain, "\0" + math_ + "\0")).split("\0")]
    return "".join(p if p.startswith("$") else p.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace(" - ", " $-$ ")
                   for p in parts)


def tex_cell(s: str) -> str:
    s = s.replace("%", r"\%").replace("_", r"\_").replace(">", "$>$")
    return re.sub(r"(?<![\w.$])-(?=\d)", "$-$", s)


# --------------------------------------------------------------------------- DTO
def table1_rows() -> list[dict]:
    rows = load_csv("table1_main.csv")
    for r in rows:
        r["em70"] = float(r["em70"])
        r["latency_ms"] = float(r["latency_ms"])
    return rows


def dto(rows: list[dict] | None = None, log_latency: bool = True, exclude: str | None = None,
        printed_inputs: bool = False) -> dict[str, dict[str, float]]:
    """Distance to optimum of every Table 1 system.

    Per dataset: completeness c = EM@70 as a fraction in [0, 1]; latency t = ln(full-request
    latency), min-max scaled to [0, 1] over the compared systems; DTO = sqrt((1 - c)^2 + t^2)
    / sqrt(2), the distance to (c = 1, t = 0). The paper's column is the mean over the three
    datasets ("mean"). `log_latency=False` scales the latency itself; `exclude` drops one
    system from the comparison; `printed_inputs=True` first rounds the inputs to the
    precision printed in Table 1 (EM@70 to 0.01 point, latency to 0.1 ms).
    """
    rows = table1_rows() if rows is None else rows
    rows = [r for r in rows if r["system"] != exclude]
    out: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        sel = [r for r in rows if r["dataset"] == ds]
        em = {r["system"]: float(pct(r["em70"], 2)) / 100 if printed_inputs else r["em70"] for r in sel}
        lat = {r["system"]: float(fmt(r["latency_ms"], 1)) if printed_inputs else r["latency_ms"] for r in sel}
        t = {s: math.log(v) if log_latency else v for s, v in lat.items()}
        lo, hi = min(t.values()), max(t.values())
        for s in em:
            out.setdefault(s, {})[ds] = math.hypot(1 - em[s], (t[s] - lo) / (hi - lo)) / math.sqrt(2)
    for s, v in out.items():
        v["mean"] = sum(v[ds] for ds in DATASETS) / len(DATASETS)
    return out


def dto_lowest(**kwargs) -> str:
    """The system with the lowest mean DTO."""
    d = dto(**kwargs)
    return min(d, key=lambda s: d[s]["mean"])


def dto_leave_one_out(system: str = "LSFR (BGE)") -> dict[str, float]:
    """DTO of `system` when each other system in turn is removed from the comparison."""
    others = [s for s in dto() if s != system]
    return {s: dto(exclude=s)[system]["mean"] for s in others}


# --------------------------------------------------------------------------- main tables
def table1_main() -> Table:
    rows = table1_rows()
    by = index(rows, "system", "dataset")
    d = dto(rows)
    sections = {"ANCE-PRF": "Dense feedback and multi-hop", "IRCoT": "LLM agents", "Top-70 (MPNet)": "LSFR and same-backbone controls"}
    out, seen = [], []
    for r in rows:
        s = r["system"]
        if s in seen:
            continue
        seen.append(s)
        if s in sections:
            out.append((sections[s], None))
        out.append((s, [r["retriever"]] + [pct(by[s, ds]["em70"]) for ds in DATASETS]
                    + [fmt(by[s, ds]["latency_ms"], 1) for ds in DATASETS] + [fmt(d[s]["mean"], 3)]))
    cols = ["System", "Retriever"] + [f"EM@70 {DATASET_NAMES[ds]}" for ds in DATASETS] + [f"ms {DATASET_NAMES[ds]}" for ds in DATASETS] + ["DTO"]
    return Table("table1_main", "Evidence completeness (EM@70, %), full-request latency (ms) and DTO", cols, out)


def dto_details() -> Table:
    d, lin = dto(), dto(log_latency=False)
    out = [(s, [fmt(v[ds], 4) for ds in DATASETS] + [fmt(v["mean"], 4), fmt(lin[s]["mean"], 4)]) for s, v in d.items()]
    return Table("dto_details", "DTO per dataset, its mean (the column of Table 1) and the linear-latency variant",
                 ["System"] + [DATASET_NAMES[ds] for ds in DATASETS] + ["Mean", "Linear latency"], out)


def table2_ablation() -> Table:
    by = index(load_json("table2_ablation.json")["records"], "system", "dataset")
    order = ["Top-70", None, "Lead sentences", "MMR", "Cross-encoder", "EfficientRAG constructor", "Selector (ours)",
             "Full LSFR (selector + F_Delta)"]
    out = []
    for s in order:
        if s is None:
            out.append(("Selection / query rule, calibration off", None))
        else:
            out.append((s, [pct(by[s, ds]["em70"]) for ds in DATASETS]))
    return Table("table2_ablation", "Second-pass controls and component ablations with BGE (EM@70, %)",
                 ["Row"] + [DATASET_NAMES[ds] for ds in DATASETS], out)


def table3_states() -> Table:
    by = index(load_json("table3_states.json")["records"], "system", "dataset")
    out = []
    for backbone in ("BGE", "MPNet"):
        for name in ("Top-70", "LSFR"):
            cells = []
            for ds in DATASETS:
                r = by[f"{name} ({backbone})", ds]
                cells += [pct(r["pr20_partial"], 1), pct(r["pr20_zero"], 1)]
            out.append((f"{backbone} / {name}", cells))
    out.append(("Number of questions in each state", None))
    for backbone in ("BGE", "MPNet"):
        cells = []
        for ds in DATASETS:
            r = by[f"LSFR ({backbone})", ds]
            cells += [thousands(r["n_partial"]), thousands(r["n_zero"])]
        out.append((f"{backbone} / questions", cells))
    cols = ["Backbone / system"] + [f"{DATASET_NAMES[ds]} {st}" for ds in DATASETS for st in ("Partial", "Zero")]
    return Table("table3_states", "Missing-evidence recovery (PR@20, %) by initial evidence state", cols, out)


def table4_downstream() -> Table:
    by = index(load_json("table4_downstream.json")["records"], "system", "dataset")
    out = [(s, [c for ds in DATASETS for c in (pct(by[s, ds]["em10"]), pct(by[s, ds]["answer_f1"]))])
           for s in ("Top-70 (BGE)", "LSFR (BGE)", "EfficientRAG", "Search-R1")]
    cols = ["System"] + [f"{DATASET_NAMES[ds]} {m}" for ds in DATASETS for m in ("EM@10", "F1")]
    return Table("table4_downstream", "Downstream EM@10 (%) and answer F1 (%) with a shared reranker and reader", cols, out)


# --------------------------------------------------------------------------- appendix tables
def appendix_controls() -> Table:
    rows = load_csv("appendix_controls.csv")
    by = index(rows, "retriever", "system", "dataset")
    out, seen = [], []
    for r in rows:
        key = (r["retriever"], r["system"])
        if key in seen:
            continue
        seen.append(key)
        cells = []
        for ds in DATASETS:
            c = by[key + (ds,)]
            top, two = float(c["top70_em70"]), float(c["two_pass_em70"])
            cells += [pct(float(c["c0_complete"])), pct(top), f"{pct(two)} ({pct(two - top, 2, True)})"]
        out.append((f"{key[0]} / {key[1]}", cells))
    cols = ["Retriever / system"] + [f"{DATASET_NAMES[ds]} {c}" for ds in DATASETS for c in ("C0", "Top-70", "Two-pass")]
    return Table("appendix_controls", "Completeness (%) of C0, of Top-70 and of the two-pass system on each retriever", cols, out)


def appendix_contrasts() -> Table:
    recs = load_json("appendix_contrasts.json")["records"]
    by = index(recs, "contrast", "dataset")
    names = []
    for r in recs:
        if r["contrast"] not in names:
            names.append(r["contrast"])
    out = []
    for n in names:
        cells = []
        for ds in DATASETS:
            r = by.get((n, ds))
            cells.append("--" if r is None else interval(r["point"], r["ci_low"], r["ci_high"]))
        out.append((n, cells))
    return Table("appendix_contrasts", "Paired contrasts on EM@70 with BGE (points, corrected 95% interval)",
                 ["Contrast"] + [DATASET_NAMES[ds] for ds in DATASETS], out)


def appendix_calibration() -> Table:
    by = index(load_json("appendix_calibration.json")["records"], "row", "dataset")
    order = ["Selector, no F_Delta", None, "Positives G_q", "Positives M_q", 0, "With C0', EM@12", "LSFR"]
    out = []
    for s in order:
        if s is None:
            out.append(("One selector, three calibrator seeds", None))
        elif s == 0:
            out.append(("Paired selector and calibrator seeds", None))
        else:
            out.append((s, [pct(by[s, ds]["em70"]) for ds in DATASETS]))
    return Table("appendix_calibration", "Calibrator training variants with BGE (EM@70, %, three seeds)",
                 ["Row"] + [DATASET_NAMES[ds] for ds in DATASETS], out)


def appendix_downstream_full() -> Table:
    by = index(load_json("appendix_downstream_full.json")["records"], "system", "dataset")
    order = [None, "First 50 documents (BGE)", "Top-70 (BGE)", "Cross-encoder (BGE)", "Supporting-fact selector (BGE)",
             "EfficientRAG constructor (BGE)", "LSFR (BGE)", 0, "Top-70 (MPNet)", "LSFR (MPNet)", "EfficientRAG", "Search-R1"]
    out = []
    for s in order:
        if s is None:
            out.append(("BGE first pass", None))
        elif s == 0:
            out.append(("Other retrievers", None))
        else:
            cells = []
            for ds in DATASETS:
                r = by.get((s, ds))
                cells += ["--"] * 3 if r is None else [pct(r["em10"]), pct(r["answer_em"]), pct(r["answer_f1"])]
            out.append((s, cells))
    cols = ["System"] + [f"{DATASET_NAMES[ds]} {m}" for ds in DATASETS for m in ("EM@10", "A-EM", "F1")]
    return Table("appendix_downstream_full", "Downstream results (%): EM@10, answer EM and answer F1", cols, out)


def appendix_downstream_states() -> Table:
    recs = [r for r in load_json("appendix_downstream_states.json")["records"] if r["contrast"] == "LSFR (BGE) - Top-70 (BGE)"]
    by = index(recs, "dataset", "state")
    out = []
    for ds in DATASETS:
        for st in ("complete", "partial", "zero"):
            r = by[ds, st]
            out.append((f"{DATASET_NAMES[ds]} / {st.capitalize()}", [thousands(r["n_questions"]), interval(r["point"], r["ci_low"], r["ci_high"])]))
    return Table("appendix_downstream_states", "Answer F1 of LSFR (BGE) minus Top-70, by the state of the BGE C0",
                 ["Dataset / state", "n", "F1 difference"], out)


def appendix_transfer_datasets() -> Table:
    by = index(load_json("appendix_transfer_datasets.json")["records"], "trained_on", "target", "calibrator")
    out = [("MMR (no training)", [pct(by[None, t, "off"]["em70"]) for t in DATASETS])]
    for mode, title in (("off", "Selector, no F_Delta"), ("on", "Selector and F_Delta")):
        out.append((title, None))
        for s in DATASETS:
            out.append((f"{DATASET_NAMES[s]} ({'no ' if mode == 'off' else ''}F_Delta)", [pct(by[s, t, mode]["em70"]) for t in DATASETS]))
    return Table("appendix_transfer_datasets", "Selector transfer between datasets with BGE (EM@70, %, rows: trained on)",
                 ["Trained on"] + [f"Target {DATASET_NAMES[ds]}" for ds in DATASETS], out)


def appendix_sensitivity() -> Table:
    d = load_json("appendix_sensitivity.json")
    L = index(d["L"], "dataset", "L", "calibrator")
    K = index(d["K_doc"], "dataset", "k_doc")
    out = [(DATASET_NAMES[ds], [pct(L[ds, l, "on"]["em70"]) for l in (1, 2, 3)] + [pct(L[ds, l, "off"]["em70"]) for l in (1, 2, 3)]
            + [pct(K[ds, k]["em70"]) for k in (8, 16, 32, 50)]) for ds in DATASETS]
    cols = ["Dataset"] + [f"L={l} F_Delta" for l in (1, 2, 3)] + [f"L={l} no F_Delta" for l in (1, 2, 3)] + [f"K_doc={k}" for k in (8, 16, 32, 50)]
    return Table("appendix_sensitivity", "EM@70 (%) on validation questions when one setting varies (BGE, seed-42 selector)", cols, out)


BUDGET_COLUMNS = ((50, 5), (50, 10), (50, 20), (50, 40), (20, 20), (100, 20))


def appendix_budget() -> Table:
    by = index(load_json("appendix_budget.json")["records"], "dataset", "k0", "k1")
    out = []
    for ds in DATASETS:
        cells = [by[(ds,) + c] for c in BUDGET_COLUMNS]
        out.append((f"{DATASET_NAMES[ds]} / LSFR", [pct(c["lsfr_complete"]) for c in cells]))
        out.append((f"{DATASET_NAMES[ds]} / One pass", [pct(c["one_pass_complete"]) for c in cells]))
        out.append((f"{DATASET_NAMES[ds]} / Depth", [str(c["one_pass_depth_to_match"]) if c["one_pass_depth_to_match"] is not None
                                                      else f">{c['one_pass_depth_exceeds']}" for c in cells]))
    return Table("appendix_budget", "Budget sensitivity on the development sets (BGE, three seeds)",
                 ["Dataset / row"] + [f"({a},{b})" for a, b in BUDGET_COLUMNS], out)


def appendix_native_agents() -> Table:
    by = index(load_json("appendix_native_agents.json")["records"], "agent", "dataset")
    out = [(f"{a} / {DATASET_NAMES[ds]}", [pct(by[a, ds]["native_complete"], 1), fmt(by[a, ds]["mean_documents"], 1),
                                            fmt(by[a, ds]["mean_searches"], 2), pct(by[a, ds]["two_pass_em70_same_questions"], 1)])
           for a in ("Search-R1", "ReSearch", "IRCoT") for ds in DATASETS]
    return Table("appendix_native_agents", "Native stopping policies on the 200 timing questions per dataset",
                 ["Agent / dataset", "Native", "Docs", "Searches", "Two-pass"], out)


def appendix_native_f1() -> Table:
    by = index(load_json("appendix_native_f1.json")["records"], "system", "dataset")
    out = [(s, [pct(by[s, ds]["answer_f1"]) for ds in DATASETS])
           for s in ("Top-70 (BGE)", "LSFR (BGE)", "Search-R1, two-pass", "Search-R1, native", "ReSearch, native")]
    return Table("appendix_native_f1", "Answer F1 (%) of the shared reader on the 200 timing questions per dataset",
                 ["System"] + [DATASET_NAMES[ds] for ds in DATASETS], out)


# --------------------------------------------------------------------------- numbers quoted in the text
def text_numbers() -> dict[str, str]:
    """Numbers the running text quotes and no table cell shows, keyed by a short name.

    Lists follow the order HotpotQA, 2Wiki, MuSiQue unless the key says otherwise.
    """
    n: dict[str, str] = {}
    t1 = index(table1_rows(), "system", "dataset")
    em = lambda s, ds: t1[s, ds]["em70"]
    lat = lambda s, ds: t1[s, ds]["latency_ms"]
    agents = ("IRCoT", "Search-R1", "ReSearch")

    # Section 4.2
    n["lsfr_bge_gain_over_top70"] = span([em("LSFR (BGE)", ds) - em("Top-70 (BGE)", ds) for ds in DATASETS], 1, 100)
    n["lsfr_mpnet_gain_over_top70"] = span([em("LSFR (MPNet)", ds) - em("Top-70 (MPNet)", ds) for ds in DATASETS], 1, 100)
    second = {ds: lat("LSFR (BGE)", ds) - lat("Top-70 (BGE)", ds) for ds in DATASETS}
    n["second_pass_ms_bge"] = span(second.values(), 0)
    n["lsfr_bge_max_latency_ms"] = fmt(max(lat("LSFR (BGE)", ds) for ds in DATASETS), 1)
    n["lsfr_bge_minus_searchr1_hotpotqa"] = pct(em("LSFR (BGE)", "hotpotqa") - em("Search-R1", "hotpotqa"), 1)
    n["efficientrag_minus_lsfr_bge_musique"] = pct(em("EfficientRAG", "musique") - em("LSFR (BGE)", "musique"), 1)
    n["searchr1_minus_lsfr_bge_musique"] = pct(em("Search-R1", "musique") - em("LSFR (BGE)", "musique"), 1)
    n["searchr1_latency_s"] = span([lat("Search-R1", ds) / 1000 for ds in DATASETS], 1)
    n["speedup_over_efficientrag"] = span([lat("EfficientRAG", ds) / lat("LSFR (BGE)", ds) for ds in DATASETS], 0)
    n["speedup_over_agents"] = span([lat(a, ds) / lat("LSFR (BGE)", ds) for a in agents for ds in DATASETS], 0)
    n["lsfr_bge_latency_share_of_agents_max_pct"] = pct(max(lat("LSFR (BGE)", ds) / lat(a, ds) for a in agents for ds in ("hotpotqa", "2wiki")), 1)
    n["dto_lowest_system"] = dto_lowest()
    loo = dto_leave_one_out()
    n["dto_leave_one_out_lsfr_bge"] = span(loo.values(), 3)
    n["dto_leave_one_out_lsfr_bge_always_lowest"] = str(all(dto_lowest(exclude=s) == "LSFR (BGE)" for s in loo))
    lin = dto(log_latency=False)
    n["dto_linear_latency_lsfr_bge"] = fmt(lin["LSFR (BGE)"]["mean"], 3)
    n["dto_linear_latency_efficientrag"] = fmt(lin["EfficientRAG"]["mean"], 3)

    # Section 4.3 and Appendix C
    t2 = index(load_json("table2_ablation.json")["records"], "system", "dataset")
    e2 = lambda s, ds: t2[s, ds]["em70"]
    n["lead_and_mmr_gain_over_top70"] = span([e2(s, ds) - e2("Top-70", ds) for s in ("Lead sentences", "MMR") for ds in DATASETS], 0, 100)
    n["selector_minus_cross_encoder_hotpotqa_2wiki"] = ", ".join(pct(e2("Selector (ours)", ds) - e2("Cross-encoder", ds), 1) for ds in ("hotpotqa", "2wiki"))
    n["f_delta_gain_bge"] = ", ".join(pct(e2("Full LSFR (selector + F_Delta)", ds) - e2("Selector (ours)", ds), 1) for ds in DATASETS)
    n["em70_seed_std_2wiki_constructor_vs_selector"] = f"{pct(t2['EfficientRAG constructor', '2wiki']['em70_seed_std'])} vs {pct(t2['Selector (ours)', '2wiki']['em70_seed_std'])}"
    n["pr20_partial_selector_no_f_delta"] = ", ".join(pct(t2["Selector (ours)", ds]["pr20_partial"], 1) for ds in DATASETS)
    n["pr20_partial_mmr"] = ", ".join(pct(t2["MMR", ds]["pr20_partial"], 1) for ds in DATASETS)
    cal = index(load_json("appendix_calibration.json")["records"], "row", "dataset")
    n["seed42_selector_no_f_delta_em70"] = ", ".join(pct(cal["Seed-42 selector, no F_Delta", ds]["em70"]) for ds in DATASETS)
    con = index(load_json("appendix_contrasts.json")["records"], "contrast", "dataset")
    n["calibrator_positives_max_abs_diff"] = fmt(max(abs(dec(con["Calibrator positives M_q - G_q", ds]["point"])) for ds in DATASETS) * 100, 2)
    n["c0_prime_recipe_max_abs_diff_to_lsfr"] = pct(max(abs(cal["With C0', EM@12", ds]["em70"] - cal["LSFR", ds]["em70"]) for ds in DATASETS), 2)

    # Section 4.4
    st = index(load_json("table3_states.json")["records"], "system", "dataset")
    lsfr_partial = [st[s, ds]["pr20_partial"] for s in ("LSFR (BGE)", "LSFR (MPNet)") for ds in DATASETS]
    top_partial = [st[s, ds]["pr20_partial"] for s in ("Top-70 (BGE)", "Top-70 (MPNet)") for ds in DATASETS]
    n["pr20_partial_lsfr_pct"] = span(lsfr_partial, 0, 100)
    n["pr20_partial_top70_pct"] = span(top_partial, 0, 100)
    n["pr20_zero_mpnet_lsfr_over_top70"] = span([st["LSFR (MPNet)", ds]["pr20_zero"] / st["Top-70 (MPNet)", ds]["pr20_zero"] for ds in DATASETS], 0)
    n["bge_zero_state_max_questions"] = str(max(st["LSFR (BGE)", ds]["n_zero"] for ds in DATASETS))
    n["bge_2wiki_partial_questions"] = thousands(st["LSFR (BGE)", "2wiki"]["n_partial"])

    # Section 4.5 and Appendix D
    dn = index(load_json("appendix_downstream_full.json")["records"], "system", "dataset")
    gap = lambda a, b, m, ds: dn[a, ds][m] - dn[b, ds][m]
    n["downstream_em10_gain_bge"] = ", ".join(pct(gap("LSFR (BGE)", "Top-70 (BGE)", "em10", ds), 1) for ds in DATASETS)
    n["downstream_f1_gain_bge"] = ", ".join(pct(gap("LSFR (BGE)", "Top-70 (BGE)", "answer_f1", ds), 1) for ds in DATASETS)
    n["downstream_f1_max_gap_to_best_two_pass"] = pct(max(max(dn[s, ds]["answer_f1"] for s in ("EfficientRAG", "Search-R1")) - dn["LSFR (BGE)", ds]["answer_f1"] for ds in DATASETS), 1)
    n["downstream_em10_gain_mpnet"] = ", ".join(pct(gap("LSFR (MPNet)", "Top-70 (MPNet)", "em10", ds), 1) for ds in DATASETS)
    n["downstream_f1_gain_mpnet"] = ", ".join(pct(gap("LSFR (MPNet)", "Top-70 (MPNet)", "answer_f1", ds), 1) for ds in DATASETS)
    n["downstream_em10_lsfr_minus_cross_encoder"] = span([gap("LSFR (BGE)", "Cross-encoder (BGE)", "em10", ds) for ds in DATASETS], 1, 100)
    n["downstream_f1_lsfr_minus_cross_encoder"] = span([gap("LSFR (BGE)", "Cross-encoder (BGE)", "answer_f1", ds) for ds in DATASETS], 1, 100)
    n["downstream_lsfr_minus_supporting_fact_hotpotqa"] = f"{pct(gap('LSFR (BGE)', 'Supporting-fact selector (BGE)', 'em10', 'hotpotqa'), 1)} EM@10, {pct(gap('LSFR (BGE)', 'Supporting-fact selector (BGE)', 'answer_f1', 'hotpotqa'), 1)} F1"
    n["downstream_lsfr_minus_constructor_2wiki"] = f"{pct(gap('LSFR (BGE)', 'EfficientRAG constructor (BGE)', 'em10', '2wiki'), 1)} EM@10, {pct(gap('LSFR (BGE)', 'EfficientRAG constructor (BGE)', 'answer_f1', '2wiki'), 1)} F1"
    ds_states = load_json("appendix_downstream_states.json")["records"]
    sts = index(ds_states, "contrast", "metric", "dataset", "state")
    top = "LSFR (BGE) - Top-70 (BGE)"
    first50 = "LSFR (BGE) - First 50 documents (BGE)"
    n["downstream_f1_gain_partial_range"] = span([sts[top, "answer_f1", ds, "partial"]["point"] for ds in DATASETS], 1, 100, True)
    n["downstream_f1_gain_complete_2wiki"] = pct(sts[top, "answer_f1", "2wiki", "complete"]["point"], 2, True)
    n["complete_state_em10_drop_vs_first50"] = ", ".join(pct(-sts[first50, "em10", ds, "complete"]["point"], 1) for ds in DATASETS)
    n["complete_state_f1_drop_vs_first50_hotpotqa"] = pct(-sts[first50, "answer_f1", "hotpotqa", "complete"]["point"], 1)

    tx = load_json("text_numbers.json")
    hops = index(tx["musique_downstream_by_hops"], "system", "hops")
    for h in (2, 3, 4):
        a, b = hops["LSFR (BGE)", h], hops["Top-70 (BGE)", h]
        n[f"musique_{h}hop_gain_em10_f1_n"] = f"{pct(a['em10'] - b['em10'], 1, True)} / {pct(a['answer_f1'] - b['answer_f1'], 1, True)} ({thousands(a['n_questions'])})"
    e2e = index(tx["end_to_end_latency_ms"], "system", "dataset")
    n["top70_bge_question_to_answer_ms"] = ", ".join(fmt(e2e["Top-70 (BGE)", ds]["total_ms"], 0) for ds in DATASETS)
    n["second_pass_share_of_question_to_answer_max_pct"] = fmt(max(second[ds] / e2e["Top-70 (BGE)", ds]["total_ms"] for ds in DATASETS) * 100, 1)
    n["lsfr_bge_question_to_answer_max_s"] = fmt(max(e2e["LSFR (BGE)", ds]["total_ms"] for ds in DATASETS) / 1000, 2)

    # Appendix A
    cs = index(tx["corpus_and_splits"], "dataset")
    n["corpus_documents"] = ", ".join(thousands(cs[ds,]["n_documents"]) for ds in DATASETS)
    n["hotpotqa_index_sentences"] = thousands(tx["hotpotqa_index_sentences"])
    n["train_validation_questions"] = ", ".join(f"{thousands(cs[ds,]['n_train'])}/{thousands(cs[ds,]['n_validation'])}" for ds in DATASETS)
    n["development_questions"] = ", ".join(thousands(cs[ds,]["n_development"]) for ds in DATASETS)
    n["gold_documents_shared_with_development"] = str(max(cs[ds,][f"gold_documents_shared_with_development_by_{k}"] for ds in DATASETS for k in ("identifier", "text")))
    fallback = index(tx["efficientrag_fallback_to_question"], "dataset")
    n["efficientrag_fallback_pct_hotpotqa"] = pct(fallback["hotpotqa",]["share"], 0)
    n["gpu_vs_cpu_index_em70_max_abs_diff"] = pct(max(abs(r["em70_gpu"] - r["em70_cpu"]) for r in tx["gpu_vs_cpu_index_em70"]), 2)
    fb = index(tx["feedback_construction_ms"], "system", "dataset")
    f = lambda s: [fb[s, ds]["mean_ms"] for ds in DATASETS]
    n["feedback_construction_ms_lsfr_bge"] = span(f("LSFR (BGE)"), 0)
    n["feedback_construction_ms_ance_prf"] = span(f("ANCE-PRF"), 0)
    n["feedback_construction_ms_efficientrag"] = span(f("EfficientRAG"), 0)
    n["feedback_construction_ms_colbert_prf"] = span(f("ColBERT-PRF"), 0)
    n["feedback_construction_s_agents"] = span([v / 1000 for a in agents for v in f(a)], 1)
    n["second_search_ms_lsfr_bge"] = span([second[ds] - fb["LSFR (BGE)", ds]["mean_ms"] for ds in DATASETS], 0)
    mem = tx["gpu_memory_peak"]
    gib = lambda s: max(r["gpu_peak_bytes"] for r in mem if r["system"] == s) / 2 ** 30
    n["gpu_memory_gib_lsfr_bge"] = fmt(gib("LSFR (BGE)"), 2)
    n["gpu_memory_gib_top70_bge"] = fmt(gib("Top-70 (BGE)"), 2)
    n["gpu_memory_gib_searchr1_research"] = span([gib("Search-R1"), gib("ReSearch")], 1)
    n["gpu_memory_gib_ircot"] = fmt(gib("IRCoT"), 1)
    n["bge_training_gpu_hours_total"] = fmt(tx["bge_training_gpu_hours"]["total"], 1)
    n["bge_training_gpu_hours_teacher"] = fmt(tx["bge_training_gpu_hours"]["teacher"], 1)
    mp = index(tx["mpnet_selector"], "dataset")
    n["f_delta_gain_mpnet"] = ", ".join(pct(mp[ds,]["em70_lsfr"] - mp[ds,]["em70_selector_no_f_delta"], 1) for ds in DATASETS)

    # Appendix E
    lab = index(tx["sentence_labels"], "dataset")
    n["label_positive_rate_pct"] = ", ".join(pct(lab[ds,]["positive_rate"], 1) for ds in DATASETS)
    n["label_question_coverage_pct"] = ", ".join(pct(lab[ds,]["question_coverage"], 0) for ds in DATASETS)
    n["label_cohen_kappa_bge_vs_mpnet"] = ", ".join(fmt(lab[ds,]["cohen_kappa_bge_vs_mpnet"], 2) for ds in DATASETS)
    sel = index(tx["selected_sentences"], "rule", "dataset")
    for rule, key in (("Selector", "selector"), ("Cross-encoder", "cross_encoder"), ("MMR", "mmr")):
        n[f"selected_from_gold_document_pct_{key}"] = ", ".join(pct(sel[rule, ds]["from_gold_document_in_c0"], 0) for ds in DATASETS)
    for rule, key in (("Selector", "selector"), ("Cross-encoder", "cross_encoder")):
        n[f"selected_names_missing_title_pct_{key}_hotpotqa_2wiki"] = ", ".join(pct(sel[rule, ds]["names_missing_gold_title"], 0) for ds in ("hotpotqa", "2wiki"))
    n["selected_names_missing_title_pct_musique_max"] = pct(max(r["names_missing_gold_title"] for r in tx["selected_sentences"] if r["dataset"] == "musique"), 1)
    enc = tx["encoder_transfer_no_calibrator"]
    native_wins = [r for r in enc if r["em70_native_selector"] > r["em70_mmr"]]
    n["encoder_transfer_settings_above_mmr"] = f"{sum(r['em70_transferred_selector'] > r['em70_mmr'] for r in enc)} of {len(enc)}"
    n["encoder_transfer_retention_pct"] = span([r["retention_of_gain_over_mmr"] for r in native_wins], 0, 100)
    n["encoder_transfer_behind_native"] = span([-r["transferred_minus_native"] for r in native_wins], 1, 100)
    tr = index(load_json("appendix_transfer_datasets.json")["records"], "trained_on", "target", "calibrator")
    off_diag = [(s, t) for t in DATASETS for s in DATASETS if s != t]
    two_hop = [(s, t) for s, t in off_diag if t in ("hotpotqa", "2wiki")]
    n["dataset_transfer_all_above_mmr"] = str(all(tr[s, t, "off"]["em70"] > tr[None, t, "off"]["em70"] for s, t in off_diag))
    n["dataset_transfer_retention_pct_hotpotqa_2wiki"] = span([tr[s, t, "off"]["retention_of_gain_over_mmr"] for s, t in two_hop], 0, 100)
    n["dataset_transfer_behind_native_hotpotqa_2wiki"] = span([tr[t, t, "off"]["em70"] - tr[s, t, "off"]["em70"] for s, t in two_hop], 1, 100)
    n["dataset_transfer_max_abs_diff_musique"] = pct(max(abs(tr[s, "musique", "off"]["em70"] - tr["musique", "musique", "off"]["em70"]) for s in ("hotpotqa", "2wiki")), 1)
    n["dataset_transfer_calibrator_gain"] = span([tr[s, t, "on"]["em70"] - tr[s, t, "off"]["em70"] for s, t in off_diag], 1, 100, True)
    n["dataset_transfer_gap_to_full_model_hotpotqa_2wiki"] = span([tr[t, t, "on"]["em70"] - tr[s, t, "on"]["em70"] for s, t in two_hop], 1, 100)

    # Appendix F
    sens = load_json("appendix_sensitivity.json")
    L = index(sens["L"], "dataset", "L", "calibrator")
    K = index(sens["K_doc"], "dataset", "k_doc")
    top_val = index(sens["top70_on_validation"], "dataset")
    n["top70_2wiki_validation_vs_development"] = f"{pct(top_val['2wiki',]['top70_em70'], 1)} vs {pct(em('Top-70 (BGE)', '2wiki'), 1)}"
    n["f_delta_gain_by_L_validation"] = span([L[ds, l, "on"]["em70"] - L[ds, l, "off"]["em70"] for ds in DATASETS for l in (1, 2, 3)], 1, 100, True)
    n["L1_minus_L3_validation"] = span([L[ds, 1, "on"]["em70"] - L[ds, 3, "on"]["em70"] for ds in DATASETS], 1, 100)
    n["k_doc_max_em70_change"] = pct(max(max(K[ds, k]["em70"] for k in (8, 16, 32, 50)) - min(K[ds, k]["em70"] for k in (8, 16, 32, 50)) for ds in DATASETS), 1)
    kt = index(sens["feedback_construction_ms_by_k_doc"], "dataset", "k_doc")
    n["k_doc_50_over_16_feedback_time"] = span([kt[ds, 50]["mean_ms"] / kt[ds, 16]["mean_ms"] for ds in DATASETS], 1)
    bud = index(load_json("appendix_budget.json")["records"], "dataset", "k0", "k1")
    n["budget_gain_over_one_pass"] = span([bud[(ds,) + c]["lsfr_complete"] - bud[(ds,) + c]["one_pass_complete"] for ds in DATASETS for c in BUDGET_COLUMNS], 1, 100)
    n["one_pass_depth_to_match_50_20"] = ", ".join(str(bud[ds, 50, 20]["one_pass_depth_to_match"]) if bud[ds, 50, 20]["one_pass_depth_to_match"] is not None
                                                  else f">{bud[ds, 50, 20]['one_pass_depth_exceeds']}" for ds in DATASETS)
    sp = index(sens["budget_splits_no_calibrator"], "dataset", "k0", "k1")
    n["split_40_30_max_abs_diff_to_50_20_validation"] = pct(max(abs(sp[ds, 40, 30]["em"] - sp[ds, 50, 20]["em"]) for ds in DATASETS), 1)

    # Appendix G
    nat = load_json("appendix_native_agents.json")["records"]
    rl = [r for r in nat if r["agent"] in ("Search-R1", "ReSearch")]
    n["native_searches_searchr1_research"] = span([r["mean_searches"] for r in rl], 1)
    n["native_documents_searchr1_research"] = span([r["mean_documents"] for r in rl], 0)
    n["native_cap_reached_max_pct_searchr1_research"] = pct(max(r["fraction_reached_max_searches"] for r in rl), 1)
    n["native_cap_reached_pct_ircot"] = span([r["fraction_reached_max_searches"] for r in nat if r["agent"] == "IRCoT"], 0, 100)
    nf = index(load_json("appendix_native_f1.json")["records"], "system", "dataset")
    n["native_f1_advantage_over_lsfr_bge"] = span([nf[a, ds]["answer_f1"] - nf["LSFR (BGE)", ds]["answer_f1"] for a in ("Search-R1, native", "ReSearch, native") for ds in DATASETS], 1, 100)
    n["native_agent_latency_s"] = span([r["mean_ms"] / 1000 for r in tx["native_agent_latency_ms"]], 1)
    return n


def text_numbers_table() -> Table:
    return Table("text_numbers", "Numbers quoted in the running text (HotpotQA, 2Wiki, MuSiQue unless named)",
                 ["Name", "Value"], [(k, [v]) for k, v in text_numbers().items()])


TABLES = {
    "table1_main": table1_main,
    "table2_ablation": table2_ablation,
    "table3_states": table3_states,
    "table4_downstream": table4_downstream,
    "appendix_controls": appendix_controls,
    "appendix_contrasts": appendix_contrasts,
    "appendix_calibration": appendix_calibration,
    "appendix_downstream_full": appendix_downstream_full,
    "appendix_downstream_states": appendix_downstream_states,
    "appendix_transfer_datasets": appendix_transfer_datasets,
    "appendix_sensitivity": appendix_sensitivity,
    "appendix_budget": appendix_budget,
    "appendix_native_agents": appendix_native_agents,
    "appendix_native_f1": appendix_native_f1,
    "dto_details": dto_details,
    "text_numbers": text_numbers_table,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", choices=sorted(TABLES), help="print one table (default: all)")
    ap.add_argument("--latex", action="store_true", help="emit LaTeX rows instead of plain text")
    ap.add_argument("--list", action="store_true", help="list the table names and exit")
    args = ap.parse_args()
    if args.list:
        print("\n".join(TABLES))
        return
    names = [args.table] if args.table else list(TABLES)
    print("\n\n".join(TABLES[n]().latex() if args.latex else TABLES[n]().text() for n in names))


if __name__ == "__main__":
    main()

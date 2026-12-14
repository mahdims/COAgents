"""Render papers.md from papers.csv.

papers.csv is the single source of truth for the literature index. Edit the
CSV (one row per paper), then run:

    python docs/literature/build_index.py

The script groups papers by method family and writes a markdown table per
family, plus a short summary of counts by family and by problem.
"""

import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "papers.csv"
MD_PATH = HERE / "papers.md"

FAMILIES = [
    ("AR", "Constructive (autoregressive) policies and their training"),
    ("TTS", "Test-time search, adaptation, diversity and memory"),
    ("NAR", "Heatmaps, non-autoregressive prediction and search"),
    ("SAMP", "Unsupervised, sampling, diffusion and physics-inspired solvers"),
    ("IMP", "Learning to search: improvement, LNS and learned operators"),
    ("DEC", "Decomposition and large-scale solving"),
    ("MT", "Generalization, multi-task, foundation models and real-world routing"),
    ("MO", "Multi-objective combinatorial optimization"),
    ("MILP", "Learning inside MILP solvers"),
    ("LLM", "LLM-driven algorithm design and LLM solvers"),
    ("EVAL", "Benchmarks, libraries and independent evaluations"),
    ("SURV", "Surveys"),
    ("BASE", "Classical baselines and solver packages"),
    ("ENG", "Efficient attention, graph transformers and training memory"),
]


def link(text, url):
    return f"[{text}]({url})" if url else ""


def main():
    with CSV_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    fam_counts = Counter(r["family"] for r in rows)
    prob_counts = Counter(p for r in rows for p in r["problems"].split(";") if p)
    local = sum(1 for r in rows if r["local_file"])
    code = sum(1 for r in rows if r["code_url"])

    out = []
    out.append("# Paper index")
    out.append("")
    out.append(
        "Index of the papers collected for the literature reviews in this folder: "
        "[neural-co-review.md](neural-co-review.md) (learned solvers for combinatorial "
        "optimization), [large-n-memory-review.md](large-n-memory-review.md) "
        "(scaling and attention memory) and [sota-and-benchmarks.md](sota-and-benchmarks.md) "
        "(strongest methods and missing benchmarks for CVRP, VRPTW and JSSP). This file is generated from "
        "[papers.csv](papers.csv) by [build_index.py](build_index.py); edit the CSV, "
        "not this file."
    )
    out.append("")
    out.append(
        f"{len(rows)} papers, {local} with a local PDF in `docs/literature/papers/` "
        f"(untracked; re-download from the paper link), {code} with a code repository "
        "that was checked to exist. Citation counts are a rough guide only: they come "
        "from two sources (Semantic Scholar or OpenAlex, as named per row in the CSV), "
        "were read in December 2026, and are not comparable across sources."
    )
    out.append("")
    out.append("Counts by family: " + ", ".join(
        f"{code_} {fam_counts.get(code_, 0)}" for code_, _ in FAMILIES) + ".")
    out.append("")
    out.append("Counts by problem tag: " + ", ".join(
        f"{p} {n}" for p, n in prob_counts.most_common()) + ".")
    out.append("")
    out.append(
        "The `Read` column records how deeply each paper was read for the reviews: "
        "`title` (no PDF or no usable abstract), `abstract`, `findings` (abstract, "
        "results and conclusions), or `see large-n review` (depth tags are given there)."
    )
    out.append("")
    out.append("To search: `grep -i <keyword> docs/literature/papers.csv`, or filter the "
               "CSV on the `family`, `problems`, `year` or `venue` columns.")
    out.append("")
    out.append("## Families")
    out.append("")
    for code_, name in FAMILIES:
        anchor = name.lower()
        for ch in ",:()":
            anchor = anchor.replace(ch, "")
        anchor = "-".join(anchor.split())
        out.append(f"- `{code_}` [{name}](#{anchor})")
    out.append("")

    for code_, name in FAMILIES:
        fam_rows = [r for r in rows if r["family"] == code_]
        if not fam_rows:
            continue
        fam_rows.sort(key=lambda r: (-(int(r["year"]) if r["year"] else 0), r["title"]))
        out.append(f"## {name}")
        out.append("")
        out.append("| Title | Authors | Year | Venue | Problems | Paper | Code | Local file | Read | Notes |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in fam_rows:
            paper = link(r["arxiv"] or "link", r["paper_url"])
            repo = link("code", r["code_url"])
            lf = f"`{r['local_file']}`" if r["local_file"] else "none"
            title = r["title"].replace("|", "/")
            out.append(
                f"| {title} | {r['authors']} | {r['year']} | {r['venue']} | "
                f"{r['problems'].replace(';', ', ')} | {paper} | {repo} | {lf} | "
                f"{r['read']} | {r['notes']} |"
            )
        out.append("")

    MD_PATH.write_text("\n".join(out))
    print(f"wrote {MD_PATH} ({len(rows)} papers)")


if __name__ == "__main__":
    main()

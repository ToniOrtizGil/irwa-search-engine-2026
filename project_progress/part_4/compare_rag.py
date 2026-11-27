"""Runs the baseline and the improved RAG on the same search results and saves both answers.

Run from the root: python -m project_progress.part_4.compare_rag
Needs GROQ_API_KEY in .env. Output: project_progress/part_4/rag_comparison.md
"""

import pickle
import time

from myapp.generation.rag import BaselineRAG, ImprovedRAG, get_model
from myapp.search.search_engine import SearchEngine

PROCESSED_PATH = "data/processed/processed_corpus.pkl"
OUTPUT_PATH = "project_progress/part_4/rag_comparison.md"

QUERIES = [
    "men white sneakers",
    "women v neck tshirt",
    "cheap women kurta with good rating",
    "men leather sneakers red cotton",
    "women printed kurta under 500",
    "iphone charger",
]

corpus = pickle.load(open(PROCESSED_PATH, "rb"))
engine = SearchEngine(corpus)
baseline, improved = BaselineRAG(), ImprovedRAG()

lines = ["# Baseline vs improved RAG", "", "Model: `{}`. Ranking: our score (Part 3). The baseline gets the top 20 "
         "(pid and title), the improved version the top 8 with their data.".format(get_model()), ""]
for query in QUERIES:
    result = engine.search(query)
    docs = [corpus[pid]["meta"] for pid, _ in result.ranking]
    lines += ["## " + query, "", "{} results{}. Top 5: ".format(result.total, ", relaxed search" if result.relaxed else ""), ""]
    for i, d in enumerate(docs[:5]):
        lines.append("{}. {} ({}) - Rs {} - rating {} - {}".format(
            i + 1, d["title"], d["pid"], d["selling_price"], d["average_rating"],
            "out of stock" if d["out_of_stock"] else "in stock"))
    t = time.time()
    answer_b = baseline.generate_response(query, docs)
    time_b = time.time() - t
    t = time.time()
    answer_i = improved.generate_response(
        query, docs, query_terms=result.terms,
        title_terms={pid: corpus[pid]["tokens"]["title"] for pid, _ in result.ranking[:8]},
        relaxed=result.relaxed, missing_terms=[t for t in result.terms if t not in result.matched_terms],
        conditions=result.conditions)
    time_i = time.time() - t
    lines += ["", "**Baseline** ({:.1f} s)".format(time_b), "", "```", answer_b.strip(), "```", "",
              "**Improved** ({:.1f} s)".format(time_i), "", "```", answer_i.strip(), "```", ""]
    print("done:", query)

with open(OUTPUT_PATH, "w", encoding="utf-8") as fp:
    fp.write("\n".join(lines))
print("Saved", OUTPUT_PATH)

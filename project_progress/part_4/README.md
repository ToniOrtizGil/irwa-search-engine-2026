# Part 4 - RAG, User Interface and Web Analytics

Tag: `IRWA-2026-part-4` · The report (PDF) is submitted in Aula Global.

All commands are run **from the project root** with the virtual environment active
(installation steps are in the root [README](../../README.md#quick-start-part-1)).

## 1. Configuration and run

```bash
cp .env.example .env        # write GROQ_API_KEY (free at https://console.groq.com) and a random SECRET_KEY
python web_app.py           # http://127.0.0.1:8088
```

| Variable | Default | Use |
|---|---|---|
| `SECRET_KEY` | random at every start | signs the session cookie (with a random key the analytics lose the visitor when the server restarts) |
| `DATA_FILE_PATH` | `data/fashion_products_dataset.json` | corpus provided by the instructors (git-ignored) |
| `PROCESSED_PATH` | `data/processed/processed_corpus.pkl` | processed corpus; built and saved the first time (~20 s) |
| `GROQ_API_KEY` | - | AI summary; without it the page shows "RAG is not available" and everything else works |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | the model of the template (`llama-3.1-8b-instant`) is no longer served by Groq |
| `HOST`, `PORT`, `DEBUG` | `127.0.0.1`, `8088`, off | Flask server |

The processed corpus of Parts 1-3 must be rebuilt once because the pre-processing changed in Part 4
(gender words in singular, "v neck" -> `vneck`, image urls): `web_app.py` does it automatically when the
saved corpus has no images, or run `python -m project_progress.part_1.run_preprocessing`.

## 2. Pages

| URL | Content |
|---|---|
| `/` | search box and example searches |
| `/search?q=...` | results (20 per page) with filters: ranking method, sort, minimum rating, price range, in stock only; the AI summary is loaded from `/api/summary/<search_id>` after the page is shown (`&rag=baseline` shows the template RAG) |
| `/doc/<pid>` | all the fields of a product, its images and the product details table |
| `/go/<pid>` | link to the product on Flipkart (counted as an outbound click) |
| `/dashboard` | analytics dashboard (`?bots=1` includes bots); `/api/analytics.json` downloads all the tables |

## 3. Code

| File | Content |
|---|---|
| `myapp/search/search_engine.py` | `SearchEngine.search(query, method, sort, in_stock_only, min_rating, min_price, max_price)`: conditions written in the query ("under 500", "good rating", "cheap"), AND search, relaxed search when no product has all the words, ranking with the methods of Parts 2-3 (`ours` by default), filters and sorting |
| `myapp/preprocessing/text_processing.py` | `build_terms()` of Part 1 with two changes: gender words in singular (`woman`, `man`) and `vneck` |
| `myapp/generation/rag.py` | `BaselineRAG` (template) and `ImprovedRAG` (metadata in the context, strict prompt, "no good products" handled outside the LLM, rejection of answers with unknown pids) |
| `myapp/analytics/analytics_data.py` | in-memory star schema (sessions, requests, queries, clicks), physical sessions, missions and research missions, indicators of the dashboard |
| `web_app.py` | Flask routes, session cookie, tracking of every request, clicks and dwell time |
| `templates/`, `static/styles/custom.css` | pages (Bootstrap 4.6 of the template, Chart.js 3.6.2 in the dashboard) |

## 4. RAG comparison

```bash
python -m project_progress.part_4.compare_rag     # needs GROQ_API_KEY; writes rag_comparison.md
```

It runs the baseline and the improved RAG on the same results of 6 searches. LLM answers change a little
between runs; `rag_comparison.md` is the run used in the report.

## 5. Analytics data

The tables are kept in memory (as allowed by the statement) and are lost when the server stops; download them
from `/api/analytics.json` before stopping it. The visitor id and the session id are stored in the Flask session
cookie (365 days); a physical session ends after 30 minutes without requests.

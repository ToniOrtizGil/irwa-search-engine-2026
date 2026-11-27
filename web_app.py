import json
import os
import pickle
import secrets
import time
import uuid
from collections import OrderedDict
from datetime import timedelta

from dotenv import load_dotenv
from flask import (Flask, abort, g, jsonify, redirect, render_template, request, session, url_for)
from markupsafe import Markup, escape

from myapp.analytics.analytics_data import AnalyticsData
from myapp.generation.rag import PID_PATTERN, BaselineRAG, ImprovedRAG
from myapp.preprocessing.fields import build_processed_corpus, load_raw_corpus, save_processed_corpus
from myapp.search.ranking import METHODS
from myapp.search.search_engine import DEFAULT_METHOD, SORTS, SearchEngine

load_dotenv()

ROOT = os.path.dirname(os.path.realpath(__file__))
DATA_FILE_PATH = os.path.join(ROOT, os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json"))
PROCESSED_PATH = os.path.join(ROOT, os.getenv("PROCESSED_PATH", "data/processed/processed_corpus.pkl"))
PAGE_SIZE = 20
METHOD_NAMES = {"ours": "Our score", "bm25": "BM25", "tfidf": "TF-IDF", "word2vec": "word2vec"}
SORT_NAMES = {"relevance": "Relevance", "price_low": "Price: low to high", "price_high": "Price: high to low",
              "rating": "Rating", "discount": "Discount"}

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
app.config["SESSION_COOKIE_NAME"] = os.getenv("SESSION_COOKIE_NAME") or "irwa_session"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=365)


def load_processed_corpus():
    """Processed corpus of Part 1; it is built from the raw JSON (and saved) only the first time."""
    corpus = None
    if os.path.exists(PROCESSED_PATH):
        with open(PROCESSED_PATH, "rb") as fp:
            corpus = pickle.load(fp)
    if corpus is None or "images" not in next(iter(corpus.values()))["meta"]:
        print("Building the processed corpus from", DATA_FILE_PATH)
        corpus = build_processed_corpus(load_raw_corpus(DATA_FILE_PATH))
        save_processed_corpus(corpus, PROCESSED_PATH)
    return corpus


start = time.time()
corpus = load_processed_corpus()
search_engine = SearchEngine(corpus)
analytics_data = AnalyticsData()
rag_generators = {"improved": ImprovedRAG(), "baseline": BaselineRAG()}
recent_searches = OrderedDict()  # search_id -> (SearchResult, page) for the AI summary
summaries = {}  # (search_id, variant) -> answer, so going back to the results does not call the LLM again
print("Search engine ready: {} documents in {:.1f} s".format(len(corpus), time.time() - start))


# ---------------------------------------------------------------- tracking of every request

@app.before_request
def track_session():
    if request.endpoint == "static":
        return
    g.start = time.perf_counter()
    session.permanent = True
    if "visitor_id" not in session:
        session["visitor_id"] = uuid.uuid4().hex
    session["session_id"] = analytics_data.touch_session(session.get("session_id"), session["visitor_id"],
                                                         request.remote_addr, request.headers.get("User-Agent"))


@app.after_request
def track_request(response):
    if request.endpoint != "static" and "start" in g:
        analytics_data.save_request(session.get("session_id"), request.method, request.path, request.endpoint,
                                    request.query_string.decode(errors="replace"), response.status_code,
                                    (time.perf_counter() - g.start) * 1000, request.referrer)
    return response


# ---------------------------------------------------------------- helpers for the templates

@app.template_filter("inr")
def inr(value):
    return "" if value is None else "₹{:,.0f}".format(value)


def image(meta, size=128):
    images = meta.get("images") or []
    return images[0].replace("/128/128/", "/{0}/{0}/".format(size)) if images else None


def float_arg(name):
    try:
        value = float(request.args.get(name, ""))
        return value if value >= 0 else None
    except ValueError:
        return None


def summary_html(text, result, search_id):
    """Escape the LLM answer, put the labels in bold and link every cited pid to its details page."""
    ranks = {pid: i + 1 for i, (pid, _) in enumerate(result.ranking)}
    html = str(escape(text))
    for label in ("Best match:", "Why:", "Also consider:", "Note:", "- Best Product:", "- Why:",
                  "- Alternative (optional):", "- Alternative:"):
        html = html.replace(label, "<strong>{}</strong>".format(label))

    def link(match):
        pid = match.group(0)
        if pid not in corpus:
            return pid
        url = url_for("doc_details", pid=pid, sid=search_id, r=ranks.get(pid, 0))
        return '<a href="{}">{}</a>'.format(url, pid)

    return Markup(PID_PATTERN.sub(link, html))


# ---------------------------------------------------------------- pages

@app.route("/")
def index():
    examples = ["women v neck tshirt", "men white sneakers", "women printed kurta under 600",
                "men slim jeans blue", "full sleeve sweatshirt"]
    return render_template("index.html", page_title="Search", examples=examples, methods=METHOD_NAMES)


@app.route("/search", methods=["GET", "POST"])
def search():
    if request.method == "POST":  # the form of the template
        return redirect(url_for("search", q=request.form.get("search-query", "")))

    query = request.args.get("q", "").strip()[:200]
    if not query:
        return redirect(url_for("index"))
    method = request.args.get("method", DEFAULT_METHOD)
    method = method if method in METHODS else DEFAULT_METHOD
    sort = request.args.get("sort", "relevance")
    sort = sort if sort in SORTS else "relevance"
    in_stock = request.args.get("stock") == "1"
    min_rating = float_arg("rating")
    min_price, max_price = float_arg("pmin"), float_arg("pmax")
    page = max(1, request.args.get("page", 1, type=int))

    result = search_engine.search(query, method=method, sort=sort, in_stock_only=in_stock, min_rating=min_rating,
                                  min_price=min_price, max_price=max_price)

    search_id = request.args.get("sid", type=int)
    if page == 1 or search_id not in analytics_data.queries:
        filters = {"in_stock": in_stock, "min_rating": result.min_rating, "min_price": result.min_price,
                   "max_price": result.max_price, "from_query": result.understood}
        search_id = analytics_data.save_query(session["session_id"], query, result.terms, method, result.sort, filters,
                                              result.total, result.relaxed, result.elapsed_ms)
    recent_searches[search_id] = (result, page)
    while len(recent_searches) > 500:
        recent_searches.popitem(last=False)

    n_pages = max(1, -(-result.total // PAGE_SIZE))
    page = min(page, n_pages)
    first = (page - 1) * PAGE_SIZE
    items = []
    for i, (pid, score) in enumerate(result.ranking[first:first + PAGE_SIZE]):
        meta = corpus[pid]["meta"]
        items.append({"rank": first + i + 1, "score": score, "meta": meta, "image": image(meta)})
    missing = [t for t in dict.fromkeys(result.terms) if t not in result.matched_terms]

    args = {k: v for k, v in request.args.items() if k not in ("page", "sid")}
    return render_template("results.html", page_title=query, query=query, result=result, items=items,
                           search_id=search_id, page=page, n_pages=n_pages, args=args, missing=missing,
                           method=method, sort=sort, in_stock=in_stock, min_rating=min_rating,
                           form_pmin=min_price, form_pmax=max_price, methods=METHOD_NAMES, sorts=SORT_NAMES,
                           rag_variant=request.args.get("rag", "improved"))


@app.route("/api/summary/<int:search_id>")
def summary(search_id):
    """AI summary of a search, loaded by the results page after it is shown (the page does not wait for the LLM)."""
    if search_id not in recent_searches:
        abort(404)
    result, _ = recent_searches[search_id]
    variant = request.args.get("variant", "improved")
    variant = variant if variant in rag_generators else "improved"
    generator = rag_generators[variant]
    docs = [corpus[pid]["meta"] for pid, _ in result.ranking]
    start_time = time.perf_counter()
    if (search_id, variant) in summaries:
        text = summaries[(search_id, variant)]
    elif variant == "baseline":
        text = generator.generate_response(result.query, docs)
    else:
        text = generator.generate_response(
            result.query, docs, query_terms=result.terms,
            title_terms={pid: corpus[pid]["tokens"]["title"] for pid, _ in result.ranking[:8]},
            relaxed=result.relaxed, missing_terms=[t for t in result.terms if t not in result.matched_terms],
            conditions=result.conditions)
    summaries[(search_id, variant)] = text
    return jsonify({"html": summary_html(text, result, search_id), "variant": variant,
                    "seconds": round(time.perf_counter() - start_time, 2)})


@app.route("/doc/<pid>")
def doc_details(pid):
    if pid not in corpus:
        abort(404)
    search_id = request.args.get("sid", type=int)
    rank = request.args.get("r", type=int)
    click_id = None
    if search_id is not None:
        click_id = analytics_data.save_click(session["session_id"], search_id, pid, rank, "details")
    meta = corpus[pid]["meta"]
    images = [u.replace("/128/128/", "/416/416/") for u in meta.get("images") or []]
    query = None
    if search_id in analytics_data.queries:
        query = analytics_data.queries[search_id].text
    return render_template("doc_details.html", page_title=meta["title"], doc=meta, images=images,
                           click_id=click_id, search_id=search_id, rank=rank, query=query)


@app.route("/doc_details")
def doc_details_old():
    return redirect(url_for("doc_details", pid=request.args.get("pid", ""), sid=request.args.get("search_id")))


@app.route("/go/<pid>")
def outbound(pid):
    """Link to the product on Flipkart, counted as an outbound click before the redirection."""
    if pid not in corpus or not corpus[pid]["meta"]["url"].startswith("https://www.flipkart.com/"):
        abort(404)
    analytics_data.save_click(session["session_id"], request.args.get("sid", type=int), pid,
                              request.args.get("r", type=int), "outbound")
    return redirect(corpus[pid]["meta"]["url"])


@app.route("/api/dwell", methods=["POST"])
def dwell():
    """Time spent on a details page, sent by the page with navigator.sendBeacon when the user leaves it."""
    try:
        data = json.loads(request.get_data(as_text=True) or "{}")
        ok = analytics_data.save_dwell_time(int(data["click_id"]), session.get("session_id"),
                                            float(data["ms"]) / 1000)
    except (ValueError, KeyError, TypeError):
        ok = False
    return ("", 204) if ok else ("", 400)


@app.route("/dashboard")
def dashboard():
    include_bots = request.args.get("bots") == "1"
    data = analytics_data.dashboard(corpus, include_bots=include_bots)
    return render_template("dashboard.html", page_title="Dashboard", data=data, include_bots=include_bots,
                           methods=METHOD_NAMES)


@app.route("/stats")
def stats():
    return redirect(url_for("dashboard"))


@app.route("/api/analytics.json")
def analytics_export():
    return jsonify(analytics_data.export())


if __name__ == "__main__":
    app.run(port=int(os.getenv("PORT", 8088)), host=os.getenv("HOST", "127.0.0.1"), threaded=True,
            debug=os.getenv("DEBUG", "").lower() in ("1", "true"))

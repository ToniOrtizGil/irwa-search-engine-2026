"""
Web analytics: in-memory star schema (Part 4).

Fact tables: requests, queries and clicks. Dimension tables: sessions (one row per physical session,
with the visitor context) and documents (the corpus). Every fact row points to its session; clicks
also point to the query they come from and to the document.

Physical session: requests of the same browser with less than SESSION_TIMEOUT between them.
Mission: queries of a physical session that share a product word (logical session).
Research mission: missions of the same visitor in different physical sessions that share a product word.
"""

import itertools
import statistics
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import httpagentparser

SESSION_TIMEOUT = timedelta(minutes=30)

# words that say who the product is for, not what it is: they do not make two queries the same goal
GENERIC_TERMS = {"woman", "man", "girl", "boy", "kid", "unisex"}


@dataclass
class Session:
    session_id: int
    visitor_id: str
    start: datetime
    last_seen: datetime
    ip: str
    user_agent: str
    browser: str
    browser_version: str
    os: str
    device: str
    is_bot: bool


@dataclass
class Request:
    request_id: int
    session_id: int
    timestamp: datetime
    method: str
    path: str
    endpoint: str
    query_string: str
    status: int
    duration_ms: float
    referrer: str


@dataclass
class Query:
    search_id: int
    session_id: int
    timestamp: datetime
    text: str
    terms: list
    n_words: int
    n_terms: int
    order_in_session: int
    mission_id: int
    method: str
    sort: str
    filters: dict
    n_results: int
    relaxed: bool
    elapsed_ms: float


@dataclass
class Click:
    click_id: int
    session_id: int
    search_id: int
    pid: str
    rank: int
    timestamp: datetime
    kind: str                       # "details" (result -> details page) or "outbound" (link to Flipkart)
    dwell_seconds: float = None     # time on the details page before going back


def parse_user_agent(user_agent):
    """Browser, version, operating system, device type and bot flag from the User-Agent header."""
    info = httpagentparser.detect(user_agent or "")
    browser = info.get("browser", {}) or {}
    os_info = info.get("platform", {}) or info.get("os", {}) or {}
    ua = (user_agent or "").lower()
    if any(w in ua for w in ("ipad", "tablet")):
        device = "Tablet"
    elif any(w in ua for w in ("mobile", "iphone", "android")):
        device = "Mobile"
    else:
        device = "Computer"
    is_bot = bool(info.get("bot")) or any(w in ua for w in ("bot", "crawl", "spider", "curl", "python-requests"))
    return (browser.get("name") or "Other", str(browser.get("version") or ""),
            os_info.get("name") or "Other", device, is_bot)


def part_of_day(hour):
    if 6 <= hour < 12:
        return "Morning (6-12)"
    if 12 <= hour < 18:
        return "Afternoon (12-18)"
    if 18 <= hour < 24:
        return "Evening (18-24)"
    return "Night (0-6)"


class AnalyticsData:
    """In-memory persistence of the analytics tables (lost when the server stops)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = {}      # session_id -> Session
        self.requests = []      # Request
        self.queries = {}       # search_id -> Query
        self.clicks = {}        # click_id -> Click
        self._ids = itertools.count(1)
        self._missions = itertools.count(1)

    def _next_id(self):
        return next(self._ids)

    # ------------------------------------------------------------------ collection

    def touch_session(self, session_id, visitor_id, ip, user_agent, now=None):
        """
        Return the physical session of this browser, opening a new one after SESSION_TIMEOUT of inactivity.

        Argument:
        session_id -- session id stored in the browser cookie (None the first time)
        visitor_id -- long-lived id of the browser (cookie), used for research missions
        ip, user_agent -- request context

        Returns:
        session_id of the current physical session
        """
        now = now or datetime.now()
        with self.lock:
            s = self.sessions.get(session_id)
            if s is None or s.visitor_id != visitor_id or now - s.last_seen > SESSION_TIMEOUT:
                browser, version, os_name, device, is_bot = parse_user_agent(user_agent)
                s = Session(self._next_id(), visitor_id, now, now, ip, user_agent or "", browser, version,
                            os_name, device, is_bot)
                self.sessions[s.session_id] = s
            s.last_seen = now
            return s.session_id

    def save_request(self, session_id, method, path, endpoint, query_string, status, duration_ms, referrer,
                     now=None):
        with self.lock:
            self.requests.append(Request(self._next_id(), session_id, now or datetime.now(), method, path,
                                         endpoint or "", query_string, status, duration_ms, referrer or ""))

    def save_query(self, session_id, text, terms, method, sort, filters, n_results, relaxed, elapsed_ms,
                   now=None):
        """
        Store a search and assign it to a mission: it joins the mission of the latest search of the same
        physical session that shares a product word with it, otherwise it starts a new mission. The same search repeated
        right after itself (a reload or the back button) keeps the search_id of the first one.

        Returns:
        search_id
        """
        now = now or datetime.now()
        with self.lock:
            previous = [q for q in self.queries.values() if q.session_id == session_id]
            mission = None
            if previous:
                last = previous[-1]
                # going back from a product page reloads the same results page: it is not a new search
                if (last.text.strip().lower() == text.strip().lower() and last.method == method
                        and last.sort == sort and last.filters == dict(filters)):
                    return last.search_id
                words = set(terms) - GENERIC_TERMS
                for q in reversed(previous):  # the latest search of this session about the same product
                    if words & (set(q.terms) - GENERIC_TERMS):
                        mission = q.mission_id
                        break
            if mission is None:
                mission = next(self._missions)
            q = Query(self._next_id(), session_id, now, text, list(terms), len(text.split()), len(terms),
                      len(previous) + 1, mission, method, sort, dict(filters), n_results, relaxed, elapsed_ms)
            self.queries[q.search_id] = q
            return q.search_id

    def save_click(self, session_id, search_id, pid, rank, kind, now=None):
        with self.lock:
            c = Click(self._next_id(), session_id, search_id if search_id in self.queries else None, pid, rank,
                      now or datetime.now(), kind)
            self.clicks[c.click_id] = c
            return c.click_id

    def save_dwell_time(self, click_id, session_id, seconds):
        """Dwell time sent by the details page when the user leaves it (only for the clicks of that session)."""
        with self.lock:
            c = self.clicks.get(click_id)
            if c is None or c.session_id != session_id or not 0 <= seconds < 6 * 3600:
                return False
            c.dwell_seconds = max(c.dwell_seconds or 0, seconds)
            return True

    # ------------------------------------------------------------------ reports

    def research_missions(self):
        """
        Group the missions of each visitor that share a product word, across physical sessions.

        Returns:
        list of (visitor_id, set of mission ids, set of session ids) with at least 2 sessions
        """
        by_visitor = defaultdict(dict)  # visitor -> mission -> (terms, sessions)
        for q in self.queries.values():
            visitor = self.sessions[q.session_id].visitor_id
            terms, sessions = by_visitor[visitor].setdefault(q.mission_id, (set(), set()))
            terms.update(set(q.terms) - GENERIC_TERMS)
            sessions.add(q.session_id)
        result = []
        for visitor, missions in by_visitor.items():
            groups = []  # list of [terms, missions, sessions]
            for mission_id, (terms, sessions) in missions.items():
                merged = [terms.copy(), {mission_id}, sessions.copy()]
                for g in [g for g in groups if g[0] & terms]:
                    groups.remove(g)
                    merged[0] |= g[0]
                    merged[1] |= g[1]
                    merged[2] |= g[2]
                groups.append(merged)
            result += [(visitor, m, s) for _, m, s in groups if len(s) > 1]
        return result

    def dashboard(self, corpus, include_bots=False):
        """All the indicators and series shown in the dashboard."""
        with self.lock:
            sessions = {k: v for k, v in self.sessions.items() if include_bots or not v.is_bot}
            queries = [q for q in self.queries.values() if q.session_id in sessions]
            clicks = [c for c in self.clicks.values() if c.session_id in sessions]
            requests = [r for r in self.requests if r.session_id in sessions]

        details = [c for c in clicks if c.kind == "details"]
        clicked_searches = {c.search_id for c in details if c.search_id}
        dwell = [c.dwell_seconds for c in details if c.dwell_seconds is not None]
        ranks = [c.rank for c in details if c.rank]
        q_per_session = Counter(q.session_id for q in queries)
        durations = [(s.last_seen - s.start).total_seconds() / 60 for s in sessions.values()]
        missions = Counter(q.mission_id for q in queries)

        def pct(a, b):
            return round(100 * a / b, 1) if b else 0

        kpis = {
            "visitors": len({s.visitor_id for s in sessions.values()}),
            "sessions": len(sessions),
            "requests": len(requests),
            "queries": len(queries),
            "clicks": len(details),
            "outbound": sum(1 for c in clicks if c.kind == "outbound"),
            "ctr": pct(len(clicked_searches), len(queries)),
            "zero_results": pct(sum(1 for q in queries if q.n_results == 0), len(queries)),
            "relaxed": pct(sum(1 for q in queries if q.relaxed), len(queries)),
            "mean_rank": round(statistics.mean(ranks), 2) if ranks else 0,
            "top3": pct(sum(1 for r in ranks if r <= 3), len(ranks)),
            "mean_dwell": round(statistics.mean(dwell), 1) if dwell else 0,
            "median_dwell": round(statistics.median(dwell), 1) if dwell else 0,
            "queries_per_session": round(len(queries) / len(q_per_session), 2) if q_per_session else 0,
            "terms_per_query": round(statistics.mean(q.n_words for q in queries), 2) if queries else 0,
            "session_minutes": round(statistics.mean(durations), 1) if durations else 0,
            "missions": len(missions),
            "queries_per_mission": round(len(queries) / len(missions), 2) if missions else 0,
            "research_missions": len(self.research_missions()),
        }

        def counter_series(counter, order=None):
            keys = order if order is not None else [k for k, _ in counter.most_common()]
            return {"labels": [str(k) for k in keys], "values": [counter.get(k, 0) for k in keys]}

        rank_bins = [str(i) for i in range(1, 11)] + ["11-20", "21+"]
        rank_counter = Counter(str(r) if r <= 10 else ("11-20" if r <= 20 else "21+") for r in ranks)
        dwell_bins = ["<5 s", "5-15 s", "15-30 s", "30-60 s", "1-3 min", ">3 min"]
        dwell_counter = Counter(dwell_bins[sum(d >= limit for limit in (5, 15, 30, 60, 180))] for d in dwell)

        method_queries = Counter(q.method for q in queries)
        method_clicked = Counter(self.queries[sid].method for sid in clicked_searches if sid in self.queries)
        method_ranks = defaultdict(list)
        for c in details:
            if c.search_id in self.queries:
                method_ranks[self.queries[c.search_id].method].append(c.rank)
        methods = [m for m in ("ours", "bm25", "tfidf", "word2vec") if method_queries[m]]

        top_queries = defaultdict(lambda: {"count": 0, "results": 0, "clicked": 0})
        for q in queries:
            row = top_queries[q.text.strip().lower()]
            row["count"] += 1
            row["results"] += q.n_results
            row["clicked"] += q.search_id in clicked_searches
        top_queries = sorted(({"query": k, "count": v["count"], "results": round(v["results"] / v["count"]),
                               "ctr": pct(v["clicked"], v["count"])} for k, v in top_queries.items()),
                             key=lambda r: (-r["count"], r["query"]))[:10]

        docs = defaultdict(lambda: {"clicks": 0, "ranks": [], "dwell": []})
        for c in details:
            docs[c.pid]["clicks"] += 1
            docs[c.pid]["ranks"].append(c.rank)
            if c.dwell_seconds is not None:
                docs[c.pid]["dwell"].append(c.dwell_seconds)
        top_docs = sorted(({"pid": pid, "title": corpus[pid]["meta"]["title"] if pid in corpus else pid,
                            "clicks": v["clicks"], "rank": round(statistics.mean(v["ranks"]), 1),
                            "dwell": round(statistics.mean(v["dwell"]), 1) if v["dwell"] else None}
                           for pid, v in docs.items()), key=lambda r: (-r["clicks"], r["rank"]))[:10]

        endpoints = defaultdict(list)
        for r in requests:
            endpoints[r.endpoint or r.path].append(r.duration_ms)
        endpoint_rows = sorted(({"endpoint": k, "count": len(v), "ms": round(statistics.mean(v), 1)}
                                for k, v in endpoints.items()), key=lambda r: -r["count"])

        recent_sessions = []
        for s in sorted(sessions.values(), key=lambda s: s.start, reverse=True)[:10]:
            recent_sessions.append({
                "start": s.start.strftime("%d/%m %H:%M"), "minutes": round((s.last_seen - s.start).total_seconds() / 60, 1),
                "browser": s.browser, "os": s.os, "device": s.device,
                "queries": q_per_session.get(s.session_id, 0),
                "missions": len({q.mission_id for q in queries if q.session_id == s.session_id}),
                "clicks": sum(1 for c in details if c.session_id == s.session_id)})

        return {
            "kpis": kpis,
            "hours": counter_series(Counter(q.timestamp.hour for q in queries), list(range(24))),
            "day_parts": counter_series(Counter(part_of_day(q.timestamp.hour) for q in queries),
                                        ["Morning (6-12)", "Afternoon (12-18)", "Evening (18-24)", "Night (0-6)"]),
            "ranks": counter_series(rank_counter, rank_bins),
            "dwell": counter_series(dwell_counter, dwell_bins),
            "query_length": counter_series(Counter(min(q.n_words, 8) for q in queries), list(range(1, 9))),
            "terms": counter_series(Counter(t for q in queries for t in q.terms)),
            "browsers": counter_series(Counter(s.browser for s in sessions.values())),
            "os": counter_series(Counter(s.os for s in sessions.values())),
            "devices": counter_series(Counter(s.device for s in sessions.values())),
            "methods": {"labels": methods, "queries": [method_queries[m] for m in methods],
                        "ctr": [pct(method_clicked[m], method_queries[m]) for m in methods],
                        "mean_rank": [round(statistics.mean(method_ranks[m]), 2) if method_ranks[m] else 0
                                      for m in methods]},
            "top_queries": top_queries,
            "zero_queries": sorted({q.text for q in queries if q.n_results == 0}),
            "top_docs": top_docs,
            "endpoints": endpoint_rows,
            "recent_sessions": recent_sessions,
        }

    def export(self):
        """Every table as plain lists of dicts (JSON download of the dashboard)."""
        with self.lock:
            def rows(items):
                return [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(x).items()}
                        for x in items]
            return {"sessions": rows(self.sessions.values()), "requests": rows(self.requests),
                    "queries": rows(self.queries.values()), "clicks": rows(self.clicks.values())}

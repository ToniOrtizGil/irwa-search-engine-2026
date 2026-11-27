"""
Search engine used by the web application (Part 4).

It wraps the algorithms of Parts 2 and 3 (inverted index, AND search, TF-IDF, BM25, our score and
word2vec) and adds what a real user needs: price limits written in the query ("under 500"),
filters, sorting and a relaxed search when no product contains all the query words.
"""

import re
import time
from collections import Counter
from dataclasses import dataclass, field

from myapp.preprocessing.text_processing import build_terms
from myapp.search.algorithms import conjunctive_search, rank_documents
from myapp.search.ranking import (METHODS, build_search_engine, create_doc_vectors, rank_bm25,
                                  rank_our_score, rank_word2vec, train_word2vec)

DEFAULT_METHOD = "ours"

SORTS = {
    "relevance": None,
    "price_low": lambda m: (m["selling_price"] is None, m["selling_price"] or 0),
    "price_high": lambda m: (m["selling_price"] is None, -(m["selling_price"] or 0)),
    "rating": lambda m: (m["average_rating"] is None, -(m["average_rating"] or 0)),
    "discount": lambda m: (m["discount"] is None, -(m["discount"] or 0)),
}

_NUMBER = r"(?:rs\.?|inr|₹)?\s*(\d[\d,]*)\s*(?:rs\.?|rupees|inr)?"
PRICE_PATTERNS = [
    ("between", re.compile(r"\bbetween\s+" + _NUMBER + r"\s*(?:and|to|-)\s*" + _NUMBER)),
    ("max", re.compile(r"\b(?:under|below|less\s+than|cheaper\s+than|up\s*to|max(?:imum)?|within)\s+" + _NUMBER)),
    ("min", re.compile(r"\b(?:over|above|more\s+than|min(?:imum)?|from)\s+" + _NUMBER)),
]


# words about what the user wants, not about the product: they become filters instead of search terms
RATING_PATTERN = re.compile(r"\b(?:with\s+)?(?:an?\s+)?(?:good|high|great|best|top)\s*-?\s*(?:ratings?|rated|reviews?)\b"
                            r"|\b(?:well|highly|top|best)\s*-?\s*rated\b")
CHEAP_PATTERN = re.compile(r"\b(?:cheap|cheapest|affordable|budget|inexpensive|low\s*-?\s*(?:cost|price|priced))\b")
GOOD_RATING = 4.0


def parse_query(query):
    """
    Find the parts of the query that are conditions and not product words, and remove them:
    price limits ("under 500", "between 300 and 800"), "good rating" / "top rated" (rating >= 4)
    and "cheap" / "affordable" (cheapest first).

    Argument:
    query -- raw query text

    Returns:
    (remaining text, min price, max price, min rating, sort) with None where nothing was found
    """
    text = query.lower()
    min_price = max_price = min_rating = sort = None
    for kind, pattern in PRICE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        numbers = [float(g.replace(",", "")) for g in match.groups()]
        if kind == "between":
            min_price, max_price = min(numbers), max(numbers)
        elif kind == "max":
            max_price = numbers[0]
        else:
            min_price = numbers[0]
        text = text[:match.start()] + " " + text[match.end():]
    if RATING_PATTERN.search(text):
        min_rating = GOOD_RATING
        text = RATING_PATTERN.sub(" ", text)
    if CHEAP_PATTERN.search(text):
        sort = "price_low"
        text = CHEAP_PATTERN.sub(" ", text)
    return " ".join(text.split()), min_price, max_price, min_rating, sort


@dataclass
class SearchResult:
    query: str
    terms: list
    method: str
    ranking: list                     # (pid, score) after filters and sorting
    total_matched: int                # documents returned by the AND (or relaxed) search
    relaxed: bool = False             # True if no document contained all the terms
    matched_terms: list = field(default_factory=list)
    unknown_terms: list = field(default_factory=list)
    min_price: float = None
    max_price: float = None
    min_rating: float = None
    sort: str = "relevance"
    understood: list = field(default_factory=list)  # conditions taken from the query text
    conditions: list = field(default_factory=list)  # every filter and sort applied, in words
    elapsed_ms: float = 0.0

    @property
    def total(self):
        return len(self.ranking)


class SearchEngine:
    """Index and ranking statistics of the whole corpus, built once when the web app starts."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.engine = build_search_engine(corpus, with_word2vec=False)

    def _ensure_word2vec(self):
        # training takes ~20 s, so it only happens the first time somebody chooses word2vec
        if "w2v" not in self.engine:
            self.engine["w2v"] = train_word2vec(self.corpus)
            self.engine["doc_vectors"] = create_doc_vectors(self.corpus, self.engine["w2v"])

    def _rank(self, terms, docs, method):
        e = self.engine
        if method == "tfidf":
            return rank_documents(terms, docs, e["weights"], e["idf"], e["doc_length"])
        if method == "bm25":
            return rank_bm25(terms, docs, e["term_freq"], e["idf"], e["doc_terms"], e["avg_len"])
        if method == "ours":
            return rank_our_score(terms, docs, self.corpus, e["term_freq"], e["idf"], e["doc_terms"], e["avg_len"])
        self._ensure_word2vec()
        return rank_word2vec(terms, docs, e["w2v"], e["doc_vectors"])

    def _relaxed_docs(self, terms):
        """
        Documents for a search that no product matches completely (the AND search is empty): the ones that
        contain the largest number of query terms and, among them, the most informative ones (highest sum of
        idf). For "blue skirt" (no product has both) this keeps the products with "skirt", not the 7,174 with "blue".

        Returns:
        (set of pids, list of the query terms that those documents contain)
        """
        idf = self.engine["idf"]
        found = {}
        for term in set(terms):
            for pid, _ in self.engine["index"].get(term, []):
                found.setdefault(pid, set()).add(term)
        if not found:
            return set(), []
        key = lambda ts: (len(ts), sum(idf[t] for t in ts))
        best = max(key(ts) for ts in found.values())
        docs = {pid for pid, ts in found.items() if key(ts) == best}
        matched = set().union(*(found[pid] for pid in docs))
        return docs, [t for t in dict.fromkeys(terms) if t in matched]

    def search(self, query, method=DEFAULT_METHOD, sort="relevance", in_stock_only=False,
               min_rating=None, min_price=None, max_price=None):
        """
        Search the corpus.

        Argument:
        query -- raw query text; conditions like "under 500", "good rating" or "cheap" become filters (parse_query)
        method -- "tfidf", "bm25", "ours" or "word2vec"
        sort -- "relevance" (the ranking), "price_low", "price_high", "rating" or "discount"
        in_stock_only -- remove out-of-stock products
        min_rating -- minimum average rating (products without rating are removed)
        min_price, max_price -- price limits
        The values chosen in the form win over the ones found in the query.

        Returns:
        SearchResult
        """
        start = time.perf_counter()
        method = method if method in METHODS else DEFAULT_METHOD
        text, q_min, q_max, q_rating, q_sort = parse_query(query)
        understood = []
        if min_price is None and q_min is not None:
            min_price = q_min
            understood.append("price from ₹{:,.0f}".format(q_min))
        if max_price is None and q_max is not None:
            max_price = q_max
            understood.append("price up to ₹{:,.0f}".format(q_max))
        if min_rating is None and q_rating is not None:
            min_rating = q_rating
            understood.append("rating {:g}+".format(q_rating))
        if sort == "relevance" and q_sort is not None:
            sort = q_sort
            understood.append("cheapest first")

        terms = build_terms(text)
        unknown = [t for t in dict.fromkeys(terms) if t not in self.engine["idf"]]
        docs = conjunctive_search(terms, self.engine["index"]) if terms else set()
        relaxed, matched = False, list(dict.fromkeys(terms))
        if not docs and len(set(terms)) > 1:
            docs, matched = self._relaxed_docs(terms)
            relaxed = bool(docs)

        ranking = self._rank(terms, docs, method) if docs else []
        total_matched = len(ranking)

        def keep(pid):
            m = self.corpus[pid]["meta"]
            price, rating = m["selling_price"], m["average_rating"]
            if in_stock_only and m["out_of_stock"]:
                return False
            if min_rating is not None and (rating is None or rating < min_rating):
                return False
            if min_price is not None and (price is None or price < min_price):
                return False
            if max_price is not None and (price is None or price > max_price):
                return False
            return True

        ranking = [(pid, score) for pid, score in ranking if keep(pid)]
        if SORTS.get(sort):
            # products whose title has every query word stay first: sorting the whole list by price would put
            # a cheap dhoti that mentions "kurta" in its description above the kurtas
            key, wanted = SORTS[sort], set(terms)
            ranking.sort(key=lambda r: (not wanted <= set(self.corpus[r[0]]["tokens"]["title"]),
                                        key(self.corpus[r[0]]["meta"])))  # stable: ties keep the ranking order

        conditions = []
        if min_price is not None:
            conditions.append("price from Rs {:.0f}".format(min_price))
        if max_price is not None:
            conditions.append("price up to Rs {:.0f}".format(max_price))
        if min_rating is not None:
            conditions.append("rating {:g} or more".format(min_rating))
        if in_stock_only:
            conditions.append("in stock only")
        if sort != "relevance":
            conditions.append("sorted by " + sort.replace("_", " "))

        return SearchResult(query=query, terms=terms, method=method, ranking=ranking,
                            total_matched=total_matched, relaxed=relaxed, matched_terms=matched,
                            unknown_terms=unknown, min_price=min_price, max_price=max_price,
                            min_rating=min_rating, sort=sort, understood=understood, conditions=conditions, elapsed_ms=(time.perf_counter() - start) * 1000)

"""
RAG: summary of the search results with an LLM (Groq API).

BaselineRAG is the generator given with the project template (only the pid and the title of each
product, one generic prompt). ImprovedRAG adds three improvements:
1. Context with metadata: price, discount, rating, stock, brand, main attributes and part of the
   description, plus which query words each product matches.
2. A stricter prompt (system + user messages): use only the listed products, check every requested
   attribute (gender, colour, type, price limit) against the data, cite the pid, use the real numbers.
3. "No good products" handled outside the LLM: no results -> fixed answer without calling the API;
   relaxed search (no product has all the words) -> the prompt says which words are missing; an
   answer that cites a pid that is not in the list is rejected.
"""

import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."
NO_RESULTS_ANSWER = ("There are no products in the catalogue that match this search. "
                     "Try fewer or more general words.")
PID_PATTERN = re.compile(r"\b[A-Z0-9]{16}\b")

DETAIL_KEYS = ["Color", "Fabric", "Pattern", "Ideal For", "Fit", "Type", "Neck", "Sleeve", "Occasion",
               "Closure", "Outer Material", "Sole Material", "Suitable For"]


def get_client():
    return Groq(api_key=os.environ.get("GROQ_API_KEY"))


def get_model():
    return os.environ.get("GROQ_MODEL", DEFAULT_MODEL)


class BaselineRAG:
    """The RAG of the template, unchanged except for the model name (the original one was retired)."""

    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    def generate_response(self, user_query, retrieved_docs, top_n=20, **_):
        """
        Argument:
        user_query -- raw query
        retrieved_docs -- list of product dicts (the "meta" of the processed corpus), in ranking order

        Returns:
        generated text
        """
        try:
            formatted = "\n".join(f"- PID: {d['pid']}, Title: {d['title']}" for d in retrieved_docs[:top_n])
            prompt = self.PROMPT_TEMPLATE.format(retrieved_results=formatted, user_query=user_query)
            completion = get_client().chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model=get_model())
            return completion.choices[0].message.content
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER


SYSTEM_PROMPT = """You are the shopping assistant of a fashion e-commerce search engine.
You receive the user's search and the products that the search engine returned, in ranking order,
with their real data. Help the user choose.

Rules:
- Use ONLY the products in the list and ONLY the data given for them. Never invent products, prices,
  materials or ratings.
- First find out what the user asks for: the type of product, who it is for (men/women), colour,
  material, style and price limit. Check every requested attribute against the title, the attributes
  and the description of each product. A product is a good match only if it is the requested TYPE of
  product (a t-shirt is not a sneaker, socks are not shoes) and it does not contradict any requested attribute.
- Among the good matches prefer, in this order: in stock, all the attributes matched, better rating
  (with a rating; "no rating" is unknown, not bad), lower price or bigger discount.
- Always write the PID of every product you mention, exactly as given.
- If no product is a good match, say it clearly in one sentence and, if useful, name the closest
  product and what it does not match. Do not recommend a product that is not what the user asked for.
- Be brief and concrete: use the real numbers (price in Rs, rating, discount). No more than 110 words.

Answer in this format (plain text, no tables):
Best match: <title> (PID <pid>)
Why: <one or two sentences with the facts that make it the best option>
Also consider: <title> (PID <pid>) - <half a sentence>   (optional, at most 2)
Note: <only if something requested is missing or no product fits>"""


def format_product(rank, doc, query_terms, doc_terms):
    """One product of the context: the facts the LLM needs to compare products."""
    price = f"Rs {doc['selling_price']:.0f}" if doc.get("selling_price") is not None else "unknown price"
    if doc.get("actual_price") and doc.get("discount"):
        price += f" (MRP Rs {doc['actual_price']:.0f}, {doc['discount']:.0f}% off)"
    rating = f"{doc['average_rating']:.1f}/5" if doc.get("average_rating") is not None else "no rating"
    details = doc.get("product_details") or {}
    attrs = "; ".join(f"{k}: {details[k]}" for k in DETAIL_KEYS if details.get(k))
    description = " ".join((doc.get("description") or "").split())
    if len(description) > 180:
        description = description[:180].rsplit(" ", 1)[0] + "..."
    matched = [t for t in query_terms if t in doc_terms]
    lines = [f"[{rank}] PID {doc['pid']} | {doc['title']}",
             f"    brand: {doc.get('brand') or 'unknown'} | {doc.get('sub_category') or ''} | price: {price} | "
             f"rating: {rating} | {'OUT OF STOCK' if doc.get('out_of_stock') else 'in stock'}",
             f"    query words in title: {len(matched)}/{len(query_terms)}"]
    if attrs:
        lines.append(f"    attributes: {attrs}")
    if description:
        lines.append(f"    description: {description}")
    return "\n".join(lines)


class ImprovedRAG:

    def build_messages(self, user_query, retrieved_docs, query_terms, title_terms, top_n=8,
                       relaxed=False, missing_terms=(), conditions=()):
        products = "\n".join(format_product(i + 1, d, query_terms, set(title_terms.get(d["pid"], [])))
                             for i, d in enumerate(retrieved_docs[:top_n]))
        notes = []
        if conditions:
            notes.append("Conditions already applied to the list: " + "; ".join(conditions) + ".")
        if relaxed:
            notes.append("No product in the catalogue contains all the words of the search. Missing words: "
                         + ", ".join(missing_terms) + ". Tell the user that there is no exact match.")
        user = (f"User search: \"{user_query}\"\n"
                + ("\n".join(notes) + "\n" if notes else "")
                + f"\nTop {min(top_n, len(retrieved_docs))} products returned by the search engine:\n{products}")
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    def generate_response(self, user_query, retrieved_docs, query_terms=(), title_terms=None, top_n=8,
                          relaxed=False, missing_terms=(), conditions=()):
        """
        Argument:
        user_query -- raw query
        retrieved_docs -- list of product dicts (the "meta" of the processed corpus), in ranking order
        query_terms -- processed query terms
        title_terms -- pid -> processed title terms (to tell the LLM which query words each title has)
        top_n -- number of products given to the LLM
        relaxed, missing_terms -- the search engine could not find all the words
        conditions -- filters and sorting applied to the results, in words ("price up to Rs 600")

        Returns:
        generated text
        """
        if not retrieved_docs:
            return NO_RESULTS_ANSWER
        messages = self.build_messages(user_query, retrieved_docs, list(dict.fromkeys(query_terms)),
                                       title_terms or {}, top_n, relaxed, missing_terms, conditions)
        try:
            completion = get_client().chat.completions.create(
                messages=messages, model=get_model(), temperature=0.2, max_tokens=1200,
                **({"reasoning_effort": "low"} if "gpt-oss" in get_model() else {}))
            answer = (completion.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER
        allowed = {d["pid"] for d in retrieved_docs[:top_n]}
        cited = set(PID_PATTERN.findall(answer))
        if not answer or cited - allowed:
            print(f"RAG answer rejected, unknown pids: {cited - allowed}")
            return ("The assistant could not produce a reliable summary for this search. "
                    "The results below are ordered by relevance.")
        return answer

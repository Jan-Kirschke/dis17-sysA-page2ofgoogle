import json
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

load_dotenv()

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
INDEX_NAME = os.environ.get("INDEX_NAME", "products")
BASELINE_INDEX = f"{INDEX_NAME}_baseline"
CLEANED_INDEX = f"{INDEX_NAME}_cleaned"

NOT_NEGATED = set("to a an the be just only all your my you for in of included".split())
CONNECTORS = re.compile(r"\s+(?:for|with|and|but|in|on|to|under|or)\s.*", re.I)
RM3_SKIP = set(
    "a an and are as at be by for from in is it no not of on or that the this to "
    "with without x".split()
)


def connect():
    url = os.environ.get("ELASTICSEARCH_URL", "http://localhost:9200")
    key = os.environ.get("ELASTICSEARCH_API_KEY")
    headers = {"X-API-Key": key} if key else None
    return Elasticsearch(url, headers=headers, request_timeout=120)


def find_negated(query, negation_words):
    if not negation_words:
        return ""
    pattern = rf"\s(?:{'|'.join(negation_words)})\s+([^,;()]+)"
    found = re.search(pattern, query, re.I)
    if not found:
        return ""
    negated = CONNECTORS.sub("", found[1]).split()[:3]
    if not negated or negated[0].lower() in NOT_NEGATED or negated[0][0].isdigit():
        return ""
    return " ".join(negated)


def negation_clause(negated):
    # titles that say "without rims" are what "no rims" asks for
    return {
        "bool": {
            "must": {"match": {"title": {"query": negated, "operator": "and"}}},
            "must_not": [
                {"match_phrase": {"title": f"{word} {negated}"}}
                for word in ("no", "not", "without")
            ],
        }
    }


def match_title(text, boost, **options):
    return {"match": {"title": {"query": text, "boost": boost, **options}}}


def build_query(query, config, expansion=()):
    fields = [f"{field}^{boost}" for field, boost in config["fields"].items() if boost]
    should = [
        {"multi_match": {"query": query, "type": "most_fields", "fields": fields}}
    ]
    if config["synonym_boost"]:
        boost = config["synonym_boost"]
        should.append(match_title(query, boost, analyzer="product_synonyms"))
    should += [match_title(term, weight) for term, weight in expansion]
    body = {"bool": {"should": should, "minimum_should_match": 1}}
    negated = find_negated(query, config["negation_words"])
    if negated:
        body["bool"]["must_not"] = negation_clause(negated)
    return body


def rm3_terms(query, hits, config):
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    weights = Counter()
    for hit in hits:
        terms = re.findall(r"[a-z0-9]+", hit["_source"]["title"].lower())
        for term in terms:
            weights[term] += hit["_score"] / len(terms)
    for term in query_terms | RM3_SKIP:
        weights.pop(term, None)
    best = weights.most_common(config["rm3_terms"])
    total = sum(weight for _, weight in best)
    # spread the RM3 weight over the terms, relative to the original query
    scale = config["rm3_weight"] * config["fields"]["title"] * len(query_terms)
    return [(term, scale * weight / total) for term, weight in best]


def retrieve(es, index, query, config=CONFIG):
    def run(body, size):
        response = es.search(
            index=index, query=body, size=size, track_total_hits=False
        )
        return list(response["hits"]["hits"])

    expansion = ()
    if config["rm3_docs"]:
        hits = run(build_query(query, config), config["rm3_docs"])
        expansion = rm3_terms(query, hits, config)
    hits = run(build_query(query, config, expansion), config["depth"])
    if not hits and config["fuzzy_fallback"]:
        fuzzy = {"match": {"title": {"query": query, "fuzziness": "AUTO"}}}
        hits = run(fuzzy, config["depth"])
    return hits


# trec_eval reads scores as 32 bit floats and ignores the rank column
def strictly_decreasing(ranking):
    results = []
    last = float("inf")
    for docid, score in ranking:
        last = round(min(score, last - 1e-4), 4)
        results.append((docid, last))
    return results

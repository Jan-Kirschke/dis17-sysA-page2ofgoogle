import argparse
import html
import time
from pathlib import Path

from elasticsearch import helpers

from data import clean, load_products, load_raw_products
from search import BASELINE_INDEX, CLEANED_INDEX, CONFIG, INDEX_NAME, connect

# Lucene's English stopwords without "no" and "not".
STOPWORDS = (
    "a an and are as at be but by for if in into is it of on or such "
    "that the their then there these they this to was will with"
).split()

UNITS = [
    "inches, inch => inch",
    "ounces, ounce, oz => ounce",
    "lb, lbs, pounds, pound => pound",
    "ft, feet, foot => foot",
    "gb, gigabyte, gigabytes => gb",
    "tb, terabyte, terabytes => tb",
    "ml, milliliter, milliliters, millilitre => ml",
    "liter, liters, litre, litres => liter",
    "gal, gallon, gallons => gallon",
    "pcs, pieces, piece, pc => piece",
    "pk, packs, pack => pack",
    "watt, watts => watt",
    "volt, volts => volt",
    "cm, centimeter, centimeters => cm",
    "mm, millimeter, millimeters => mm",
]

BASELINE_ANALYSIS = {
    "tokenizer": {"punctuation": {"type": "pattern", "pattern": r"[^\p{L}\p{N}]+"}},
    "analyzer": {
        "baseline": {"tokenizer": "punctuation", "filter": ["lowercase", "stop"]}
    },
}


def index_settings():
    synonyms = Path(__file__).with_name("synonyms.txt").read_text("utf-8").splitlines()
    marks = ["inch_mark", "foot_mark"]
    normalise = ["lowercase", "asciifolding", "units", "stopwords", "kstem"]
    return {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "refresh_interval": "-1",
        "similarity": {
            field: {"type": "BM25", **params}
            for field, params in CONFIG["similarity"].items()
        },
        "analysis": {
            "tokenizer": BASELINE_ANALYSIS["tokenizer"],
            "char_filter": {
                "inch_mark": {
                    "type": "pattern_replace",
                    "pattern": r"(?<=\d)\s?(?:\"|''|”|in\b(?!\s*\d))",
                    "replacement": " inch ",
                },
                "foot_mark": {
                    "type": "pattern_replace",
                    "pattern": r"(?<=\d)['’](?![a-zA-Z'])",
                    "replacement": " foot ",
                },
                # word_delimiter_graph cannot precede a synonym filter
                "split_digits": {
                    "type": "pattern_replace",
                    "pattern": r"(?<=[a-zA-Z])(?=\d)|(?<=\d)(?=[a-zA-Z])",
                    "replacement": " ",
                },
            },
            "filter": {
                "split_models": {
                    "type": "word_delimiter_graph",
                    "split_on_case_change": False,
                },
                "units": {"type": "stemmer_override", "rules": UNITS},
                "possessive": {"type": "stemmer", "language": "possessive_english"},
                "stopwords": {"type": "stop", "stopwords": STOPWORDS},
                "shop_synonyms": {
                    "type": "synonym_graph",
                    "synonyms": synonyms,
                    "lenient": True,
                },
            },
            "analyzer": {
                "product": {
                    "char_filter": marks,
                    "tokenizer": "whitespace",
                    "filter": ["split_models"] + normalise,
                },
                "product_synonyms": {
                    "char_filter": marks + ["split_digits"],
                    "tokenizer": "standard",
                    "filter": ["possessive"] + normalise + ["shop_synonyms"],
                },
                "exact": {"tokenizer": "standard", "filter": ["lowercase"]},
                **BASELINE_ANALYSIS["analyzer"],
            },
        },
    }


def text_field(name, **subfields):
    field = {"type": "text", "analyzer": "product", "similarity": name}
    return {**field, "fields": subfields} if subfields else field


BASELINE_FIELD = {"type": "text", "analyzer": "baseline"}

MAPPINGS = {
    "dynamic": "strict",
    "properties": {
        "docid": {"type": "keyword"},
        "title": text_field(
            "title",
            exact={"type": "text", "analyzer": "exact", "similarity": "title"},
            baseline=BASELINE_FIELD,
        ),
        "brand": text_field("brand", baseline=BASELINE_FIELD),
        "colour": text_field("colour", baseline=BASELINE_FIELD),
        "category": text_field("category", baseline=BASELINE_FIELD),
        "bullet_points": text_field("bullet_points", baseline=BASELINE_FIELD),
        "description": text_field("description", baseline=BASELINE_FIELD),
    },
}

BASELINE_MAPPINGS = {
    "properties": {
        "docid": {"type": "keyword"},
        "title": BASELINE_FIELD,
        "description": BASELINE_FIELD,
    }
}


def bulk_index(es, index_name, products, settings, mappings):
    es.options(ignore_status=404).indices.delete(index=index_name)
    es.indices.create(index=index_name, settings=settings, mappings=mappings)
    actions = (
        {"_index": index_name, "_id": product["docid"], "_source": product}
        for product in products
    )
    count = sum(1 for _ in helpers.parallel_bulk(es, actions, thread_count=6))
    es.indices.put_settings(index=index_name, settings={"refresh_interval": "1s"})
    es.indices.refresh(index=index_name)
    return count


def build_index(es, index_name, limit=None):
    return bulk_index(es, index_name, load_products(limit), index_settings(), MAPPINGS)


def build_baseline_index(es, index_name, limit=None, cleaned=False):
    settings = {"number_of_replicas": 0, "analysis": BASELINE_ANALYSIS}
    products = load_raw_products(limit)
    if cleaned:
        products = (
            {
                "docid": product["docid"],
                "title": html.unescape(product["title"]),
                "description": clean(product["description"]),
            }
            for product in products
        )
    return bulk_index(es, index_name, products, settings, BASELINE_MAPPINGS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--baseline",
        choices=["raw", "cleaned"],
        help="Assignment 1 index with raw or cleaned text",
    )
    args = parser.parse_args()
    es = connect()
    start = time.time()
    if args.baseline == "raw":
        name, count = BASELINE_INDEX, build_baseline_index(es, BASELINE_INDEX, args.limit)
    elif args.baseline == "cleaned":
        name = CLEANED_INDEX
        count = build_baseline_index(es, name, args.limit, cleaned=True)
    else:
        name, count = INDEX_NAME, build_index(es, INDEX_NAME, args.limit)
    print(f"Indexed {count} products into {name} in {time.time() - start:.0f}s.")

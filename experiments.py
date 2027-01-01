import argparse
import time

from evaluate import (
    METRICS,
    RUNS,
    cross_validate,
    evaluate,
    load_dev,
    report,
    save_run,
    search_all,
)
from rerank import DenseReranker, blend, dense_scores
from search import BASELINE_INDEX, CLEANED_INDEX, CONFIG, INDEX_NAME, connect, retrieve
from tune import apply_similarity

RUN_TAG = "page2ofgoogle_sysA_lex"
PLAIN = {
    **CONFIG,
    "negation_words": [],
    "synonym_boost": 0,
    "rm3_docs": 0,
    "fuzzy_fallback": False,
}
DEFAULT_BM25 = {field: {"k1": 1.2, "b": 0.75} for field in CONFIG["similarity"]}
WEIGHTS = (0.2, 0.4, 0.6, 0.8, 1.0)


def pairs(hits):
    return [(hit["_id"], hit["_score"]) for hit in hits]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, help="use a random sample of queries")
    args = parser.parse_args()
    es = connect()
    queries, qrels = load_dev(args.queries)
    print(f"{len(queries)} queries".ljust(34) + "".join(f"{m[:8]:>9}" for m in METRICS))

    def run(name, config, index=INDEX_NAME):
        started = time.time()
        results = search_all(queries, lambda query: retrieve(es, index, query, config))
        rankings = {query_id: pairs(hits) for query_id, hits in results.items()}
        report(name, evaluate(rankings, qrels), started, index=index, config=config)
        save_run(RUNS / "ablations" / f"{name}.txt", rankings, "ablation")
        return results

    text = ("title", "description")
    catalogue = text + ("brand", "colour", "category", "bullet_points")
    not_no = {"negation_words": ["not", "no"]}

    def fields(names, suffix=""):
        return {"fields": {name + suffix: 1 for name in names}}

    run("baseline", {**PLAIN, **fields(text)}, BASELINE_INDEX)
    run("+ cleaning", {**PLAIN, **fields(text)}, CLEANED_INDEX)
    # k1 = 1.2 and b = 0.75 until the tuning step, so that both analyzers are comparable
    default = {**PLAIN, **fields(catalogue), "similarity": DEFAULT_BM25}
    apply_similarity(es, INDEX_NAME, DEFAULT_BM25)
    try:
        run("+ empty texts filled", {**default, **fields(text, ".baseline")})
        run("+ catalogue fields", {**default, **fields(catalogue, ".baseline")})
        run("+ product analyzer", default)
        run("untuned + negation", {**default, **not_no})
        # the synonym clause searches the title again, so the control repeats that weight
        control = {**default["fields"], "title": 2}
        run("untuned, title weight 2", {**default, "fields": control})
        run("untuned + synonyms", {**default, "synonym_boost": 1.0})
        run("untuned + rm3", {**default, "rm3_docs": 10})
    finally:
        apply_similarity(es, INDEX_NAME, CONFIG["similarity"])
    run("tuned", PLAIN)
    run("tuned + negation", {**PLAIN, **not_no})
    run("tuned + negation incl. without", {**PLAIN, "negation_words": ["not", "no", "without"]})
    title = CONFIG["fields"]["title"]
    control = {**CONFIG["fields"], "title": title + 1}
    run(f"tuned, title weight {title + 1}", {**PLAIN, "fields": control})
    run("tuned + synonyms", {**PLAIN, "synonym_boost": 1.0})
    run("tuned + rm3", {**PLAIN, "rm3_docs": 10})

    results = run("bm25 first stage", CONFIG)
    started = time.time()
    reranker = DenseReranker(CONFIG["dense_model"])
    reranker.encode_products([hit for hits in results.values() for hit in hits])
    vectors = dict(zip(queries, reranker.encode_queries(list(queries.values()))))
    cosines = {
        query_id: dense_scores(reranker, vectors[query_id], hits)
        for query_id, hits in results.items()
        if hits
    }
    encoded = len(reranker.vectors)
    tables = []
    for weight in WEIGHTS:
        rankings = {
            query_id: blend(hits, cosines[query_id], weight) if hits else []
            for query_id, hits in results.items()
        }
        tables.append(evaluate(rankings, qrels))
        report(
            f"dense weight {weight}",
            tables[-1],
            started,
            encoded_products=encoded,
            config={**CONFIG, "dense_weight": weight},
        )
        if weight == CONFIG["dense_weight"]:
            save_run(RUNS / f"{RUN_TAG}.txt", rankings, RUN_TAG)
    held_out, chosen, _ = cross_validate(tables)
    report(
        "dense weight, cross-validated",
        held_out,
        started,
        chosen=[WEIGHTS[i] for i in chosen],
    )


if __name__ == "__main__":
    main()

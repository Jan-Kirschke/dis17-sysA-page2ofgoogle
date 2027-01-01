import argparse
import json
import random
import time
from pathlib import Path

from evaluate import cross_validate, evaluate, load_dev, report, search_all
from search import CONFIG, INDEX_NAME, connect, retrieve


def sample_config(rng):
    boosts = {
        field: rng.choice([0, 0.25, 0.5, 1, 1.5, 2, 3]) for field in CONFIG["fields"]
    }
    boosts["title"] = rng.choice([1, 2, 3, 4, 5])
    similarity = {
        field: {"k1": rng.choice([0.3, 0.6, 0.9, 1.2, 1.6]), "b": rng.choice([0, 0.2, 0.4, 0.6, 0.75])}
        for field in CONFIG["similarity"]
    }
    return {**CONFIG, "fields": boosts, "similarity": similarity}


def apply_similarity(es, index, similarity):
    # k1 and b only act at query time, but the index has to be closed to change them
    settings = {
        f"index.similarity.{field}.{name}": value
        for field, params in similarity.items()
        for name, value in params.items()
    }
    es.indices.close(index=index)
    es.indices.put_settings(index=index, settings=settings)
    es.indices.open(index=index)
    es.cluster.health(index=index, wait_for_status="yellow")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, help="use a random sample of queries")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--save", action="store_true", help="write the best config.json")
    args = parser.parse_args()
    es = connect()
    queries, qrels = load_dev(args.queries)
    rng = random.Random(17)
    configs = [CONFIG] + [sample_config(rng) for _ in range(args.trials)]
    started = time.time()
    tables = []
    best = CONFIG
    try:
        for number, config in enumerate(configs):
            trial = time.time()
            apply_similarity(es, INDEX_NAME, config["similarity"])
            results = search_all(
                queries, lambda query: retrieve(es, INDEX_NAME, query, config)
            )
            rankings = {
                query_id: [(hit["_id"], hit["_score"]) for hit in hits]
                for query_id, hits in results.items()
            }
            tables.append(evaluate(rankings, qrels))
            report(f"trial {number}", tables[-1], trial, config=config)
        held_out, chosen, winner = cross_validate(tables)
        report("bm25 tuning, cross-validated", held_out, started, chosen=chosen)
        if args.save:
            best = configs[winner]
            text = json.dumps(best, indent=2) + "\n"
            Path(__file__).with_name("config.json").write_text(text, newline="\n")
            print(f"Saved trial {winner} to config.json.")
    finally:
        apply_similarity(es, INDEX_NAME, best["similarity"])


if __name__ == "__main__":
    main()

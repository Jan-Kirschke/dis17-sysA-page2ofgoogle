import numpy as np

from data import product_text

# instruction the BGE models were trained with
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


class DenseReranker:
    def __init__(self, model_name):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = 256
        if torch.cuda.is_available():
            self.model.half()
        self.vectors = {}

    def encode(self, texts, **options):
        return self.model.encode(
            texts, batch_size=128, normalize_embeddings=True, **options
        )

    def encode_products(self, hits):
        missing = {
            hit["_id"]: product_text(hit["_source"])
            for hit in hits
            if hit["_id"] not in self.vectors
        }
        if missing:
            self.vectors.update(zip(missing, self.encode(list(missing.values()))))

    def encode_queries(self, queries):
        return self.encode(queries, prompt=QUERY_PROMPT)


def scale(scores):
    spread = scores.max() - scores.min()
    return (scores - scores.min()) / (spread or 1)


def dense_scores(reranker, query_vector, hits):
    return np.array([reranker.vectors[hit["_id"]] for hit in hits]) @ query_vector


def blend(hits, cosine, weight):
    if weight == 1:
        scores = cosine
    else:
        bm25 = np.array([hit["_score"] for hit in hits])
        scores = weight * scale(cosine) + (1 - weight) * scale(bm25)
    order = np.argsort(-scores, kind="stable")
    return [(hits[i]["_id"], 100 * float(scores[i])) for i in order]


def rerank(reranker, query, hits, weight):
    reranker.encode_products(hits)
    query_vector = reranker.encode_queries([query])[0]
    return blend(hits, dense_scores(reranker, query_vector, hits), weight)

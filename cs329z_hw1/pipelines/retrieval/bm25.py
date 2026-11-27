import heapq, math
from collections import Counter

from cs329z_hw1.pipelines.config import CONFIG
from cs329z_hw1.tokenizer import tokenize


def bm25_build(docs: list[str]) -> dict:
    """
    Input:
        ["The cat sat.", "A dog barked at the cat.", "Dogs run fast."])
    Output:
        {'postings': {'the': [(0, 1), (1, 1)], 'cat': [(0, 1), (1, 1)],
                      'sat': [(0, 1)], 'a': [(1, 1)], 'dog': [(1, 1)],
                      'barked': [(1, 1)], 'at': [(1, 1)], 'dogs': [(2, 1)],
                      'run': [(2, 1)], 'fast': [(2, 1)]},
         'lengths': [3, 6, 3], 'n': 3, 'avgdl': 4.0}
    """
    postings: dict[str, list[tuple[int, int]]] = {}
    lengths = []

    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        lengths.append(len(tokens))
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, []).append((doc_id, tf))

    n = len(docs)
    avgdl = sum(lengths) / n if n else 0.0
    return {
        "postings": postings,
        "lengths": lengths,
        "n": n,
        "avgdl": avgdl,
    }


def bm25_search(index: dict, query: str, k: int) -> list[tuple[int, float]]:
    """
    Input (k1=1.5, b=0.75):
        index = bm25_build(["The cat sat.", "A dog barked at the cat.", "Dogs run fast."])
        bm25_search(index, "cat dog", k=2)
    Output:
        [(1, 1.1843533732713976), (0, 0.5295815540797021)]
    """
    k1, b = CONFIG.bm25.k1, CONFIG.bm25.b

    if k <= 0:
        return []

    postings, lengths = index["postings"], index["lengths"]
    n, avgdl = index["n"], index["avgdl"]
    scores: dict[int, float] = {}

    for term in set(tokenize(query)):
        plist = postings.get(term)
        if not plist:
            continue

        df = len(plist)
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1)

        for doc_id, tf in plist:
            norm = k1 * (1 - b + b * lengths[doc_id] / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (k1 + 1) / (tf + norm)

    return heapq.nsmallest(
        k,
        ((d, float(s)) for d, s in scores.items()),
        key=lambda p: (-p[1], p[0]),
    )

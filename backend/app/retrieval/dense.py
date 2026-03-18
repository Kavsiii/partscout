from time import perf_counter

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
import numpy as np

from app.catalog import digest
from app.retrieval.lexical import tokens


class Dense:
    def __init__(self, parts, fixture=False):
        self.version = digest(parts)
        self.fixture = fixture
        self.encoder = None if fixture else ONNXMiniLM_L6_V2()
        self.parts = {p.code: p for p in parts}
        if fixture:
            return
        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(
            "parts-" + self.version[:18], embedding_function=self.encoder,
            configuration={"hnsw": {"space": "cosine"}},
        )
        if self.collection.count() == 0:
            self.collection.add(ids=list(self.parts), documents=[p.index_text for p in parts],
                                metadatas=[{"code": p.code} for p in parts])

    def query(self, question, allowed, limit):
        if not allowed:
            return [], 0.0, 0.0
        clock = perf_counter()
        if self.fixture:
            query = set(tokens(question))
            scored = [(len(query & set(tokens(self.parts[code].index_text))), code) for code in allowed]
            return [code for _, code in sorted(scored, key=lambda row: (-row[0], row[1]))[:limit]], 0.0, (
                perf_counter() - clock) * 1000
        vector = self.encoder([question])[0]
        encoding = (perf_counter() - clock) * 1000
        clock = perf_counter()
        result = self.collection.query(query_embeddings=[vector], where={"code": {"$in": allowed}},
                                       n_results=min(limit, len(allowed)), include=[])
        return result["ids"][0], encoding, (perf_counter() - clock) * 1000

    def exact(self, question, allowed, limit):
        if self.fixture or not allowed:
            return self.query(question, allowed, limit)[0]
        data = self.collection.get(ids=allowed, include=["embeddings"])
        query = np.array(self.encoder([question])[0])
        matrix = np.array(data["embeddings"])
        scores = (matrix @ query) / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
        return [code for _, code in sorted(zip(scores, data["ids"], strict=True),
                                           key=lambda item: (-item[0], item[1]))[:limit]]

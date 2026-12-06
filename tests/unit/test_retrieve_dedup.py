"""retrieve(): every retrieved slot is a distinct passage, and the sponsor
safety-reporting topic is queried. Fake vector store — no network."""
from types import SimpleNamespace

from sentinel_gcp.graph.nodes import retrieve as r
from sentinel_gcp.retrieval.vector_store import RetrievedChunk


def _chunk(i, score=0.5):
    return RetrievedChunk(chunk_id=f"c{i}", text=f"passage {i}", regulation_source="ICH E6(R3)",
                          jurisdiction="ICH", score=score)


class OverlappingStore:
    """Every query returns the SAME ranked list — the worst case seen live."""
    def __init__(self):
        self.queries = []

    def query(self, query_text, jurisdiction_filter=None, top_k=3):
        self.queries.append(query_text)
        return [_chunk(i, score=1 - i * 0.01) for i in range(top_k)]


def _extraction():
    return SimpleNamespace(
        sae_reporting_timeline=SimpleNamespace(value="within 24 hours"),
        inclusion_criteria=["adults"], exclusion_criteria=["pregnant"],
        primary_endpoint="Seroconversion rates",
    )


def test_no_duplicate_chunks_across_topics(monkeypatch):
    store = OverlappingStore()
    monkeypatch.setattr(r, "_get_vector_store", lambda: store)
    state = r.retrieve({"extraction": _extraction(), "jurisdiction": "EMA"})

    ids = [c["chunk_id"] for c in state["retrieved_chunks"]]
    assert len(ids) == len(set(ids)), "a passage was retrieved twice"
    expected = sum(r._TOPIC_TOP_K.values())  # all five topics apply to this extraction
    assert len(ids) == expected


def test_sponsor_safety_reporting_topic_is_queried(monkeypatch):
    store = OverlappingStore()
    monkeypatch.setattr(r, "_get_vector_store", lambda: store)
    state = r.retrieve({"extraction": _extraction(), "jurisdiction": "EMA"})

    assert any("SUSAR" in q for q in store.queries)
    assert any(c["topic"] == "sponsor_safety_reporting" for c in state["retrieved_chunks"])


def test_sponsor_topic_skipped_when_no_sae_timeline(monkeypatch):
    ext = _extraction()
    ext.sae_reporting_timeline = None
    assert r._build_topic_queries(ext)["sponsor_safety_reporting"] is None

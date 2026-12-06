"""
ingestion/upsert_to_pinecone.py — loads chunked regulation text into
the live Pinecone index. Last step of the ingestion pipeline:
fetch_regulations.py -> chunk_and_embed.py -> upsert_to_pinecone.py.

Uses Pinecone's hosted embedding model at upsert time (via upsert_records,
not raw vector upsert): Pinecone embeds the `text` field itself, so there
is no separate embedding API call.

SAFE REBUILDS — write to a NEW namespace, switch when verified:
    python -m ingestion.upsert_to_pinecone --dry-run
    python -m ingestion.upsert_to_pinecone --namespace regs-2026-12
then set PINECONE_NAMESPACE=regs-2026-12 in .env and restart the API.
The previous namespace is left untouched, so rolling back is a one-line
.env change. Writing into a namespace that already holds vectors is
refused unless --replace is given (which deletes it first): chunk IDs are
deterministic per text, so an in-place re-run would otherwise leave stale
chunks from the old chunking sitting next to the new ones.
"""
import argparse
import logging

from ingestion.chunk_and_embed import chunk_all_regulations, chunk_all_pdf_regulations
from sentinel_gcp.config import settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 96  # Pinecone's upsert_records has a practical batch limit;
                   # chunking the upsert avoids a single oversized request


def build_records():
    xml_chunks = chunk_all_regulations()
    pdf_chunks = chunk_all_pdf_regulations()  # covers ICH (PDF) + EU CTR (HTML) — see chunk_and_embed.py
    all_chunks = xml_chunks + pdf_chunks
    records = [
        {
            "_id": chunk.chunk_id,
            "text": chunk.text,               # Pinecone embeds this field automatically
            "regulation_source": chunk.regulation_source,
            "jurisdiction": chunk.jurisdiction,
            "section_ref": chunk.section_ref or "",
        }
        for chunk in all_chunks
    ]
    return all_chunks, records


def _breakdown(chunks) -> dict:
    out: dict[str, int] = {}
    for c in chunks:
        out[c.regulation_source] = out.get(c.regulation_source, 0) + 1
    return out


def _namespace_count(index, namespace: str) -> int:
    stats = index.describe_index_stats()
    namespaces = getattr(stats, "namespaces", None) or (stats.get("namespaces") if isinstance(stats, dict) else {}) or {}
    ns = namespaces.get(namespace)
    if ns is None:
        return 0
    return getattr(ns, "vector_count", None) or (ns.get("vector_count") if isinstance(ns, dict) else 0) or 0


def upsert_all_chunks(namespace: str, replace: bool = False, dry_run: bool = False):
    all_chunks, records = build_records()
    if not records:
        logger.warning("No chunks to upsert — run fetch_regulations.py first")
        return None

    approx_tokens = sum(len(r["text"]) for r in records) // 4
    print(f"\n{len(records)} chunk(s), ~{approx_tokens:,} tokens to embed")
    for source, n in sorted(_breakdown(all_chunks).items()):
        print(f"  {n:>4}  {source}")

    if dry_run:
        print("\nDry run — nothing was sent to Pinecone.")
        return _breakdown(all_chunks)

    from pinecone import Pinecone
    index = Pinecone(api_key=settings.PINECONE_API_KEY).Index(settings.PINECONE_INDEX_NAME)

    existing = _namespace_count(index, namespace)
    if existing and not replace:
        raise SystemExit(
            f"\nNamespace '{namespace}' already holds {existing} vector(s). Refusing to mix old and new "
            f"chunks. Use a new --namespace, or add --replace to delete it first."
        )
    if existing and replace:
        if namespace == settings.PINECONE_NAMESPACE:
            raise SystemExit(
                f"\n'{namespace}' is the namespace the app is currently reading (PINECONE_NAMESPACE). "
                f"Rebuild into a different namespace instead, then switch."
            )
        logger.info(f"Deleting {existing} vector(s) from namespace '{namespace}' before rebuilding")
        index.delete(delete_all=True, namespace=namespace)

    logger.info(f"Upserting {len(records)} chunk(s) to '{settings.PINECONE_INDEX_NAME}' namespace '{namespace}'")
    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i : i + BATCH_SIZE]
        index.upsert_records(namespace=namespace, records=batch)
        logger.info(f"Upserted batch {i // BATCH_SIZE + 1} ({len(batch)} records)")

    print(f"\nUpsert complete into namespace '{namespace}'.")
    print(f"To use it: set PINECONE_NAMESPACE={namespace} in .env and restart the API.")
    return _breakdown(all_chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Chunk the fetched regulations and upsert them to Pinecone.")
    parser.add_argument("--namespace", help="Target namespace, e.g. regs-2026-12 (required unless --dry-run)")
    parser.add_argument("--replace", action="store_true", help="Delete the target namespace first if it has data")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and report only; send nothing to Pinecone")
    args = parser.parse_args()
    if not args.dry_run and not args.namespace:
        parser.error("--namespace is required (or use --dry-run)")
    upsert_all_chunks(args.namespace or "", replace=args.replace, dry_run=args.dry_run)

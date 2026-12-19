"""ChromaDB retrieval and deterministic policy precedence resolution."""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from app.config import settings
from app.ingestion import get_chroma_collection, get_embedding_model


@dataclass
class RetrievedChunk:
    """A single retrieved document chunk with relevance score and metadata."""

    text: str
    doc_id: str
    doc_name: str
    page: int
    authority_level: int
    effective_date: str
    supersedes: str
    score: float


@dataclass
class RetrievalResult:
    """Resolved policy chunks plus notes on superseded or conflicting documents."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    superseded_notes: list[str] = field(default_factory=list)
    conflict_flagged: bool = False


def _date_to_int(date_str: str) -> int:
    """Convert YYYY-MM-DD to an integer for descending sort; invalid dates sort lowest."""
    digits = date_str.replace("-", "").strip()
    return int(digits) if digits.isdigit() and len(digits) == 8 else 0


def resolve_precedence(
    candidates: list[RetrievedChunk],
    as_of_date: str | None = None,
) -> RetrievalResult:
    """Apply date applicability, explicit supersession, authority level, and recency rules."""
    target_date = as_of_date or date.today().isoformat()
    active: list[RetrievedChunk] = []
    notes: list[str] = []

    # 1. Exclude policies not yet effective as of target_date
    for chunk in candidates:
        if chunk.effective_date and chunk.effective_date > target_date:
            notes.append(
                f"Upcoming policy {chunk.doc_id} ({chunk.doc_name}) takes effect on "
                f"{chunk.effective_date} and is not yet active on {target_date}."
            )
            continue
        active.append(chunk)

    if not active:
        return RetrievalResult(chunks=[], superseded_notes=notes, conflict_flagged=False)

    # 2. Explicit supersession (only authority levels 1 and 2 can supersede another doc)
    superseded_by: dict[str, str] = {}
    for chunk in active:
        if chunk.authority_level <= 2 and chunk.supersedes:
            for old_id in chunk.supersedes.split(";"):
                cleaned = old_id.strip()
                if cleaned:
                    superseded_by[cleaned] = f"{chunk.doc_id} (effective {chunk.effective_date})"

    filtered: list[RetrievedChunk] = []
    noted_superseded: set[str] = set()
    for chunk in active:
        if chunk.doc_id in superseded_by:
            if chunk.doc_id not in noted_superseded:
                notes.append(f"{chunk.doc_id} was superseded by {superseded_by[chunk.doc_id]}.")
                noted_superseded.add(chunk.doc_id)
            continue
        filtered.append(chunk)

    # 3 & 4. Sort by authority_level ASC (1 beats 3), then effective_date DESC (newest wins)
    filtered.sort(
        key=lambda c: (c.authority_level, -_date_to_int(c.effective_date), -c.score)
    )

    # Note lower-priority or older documents that were overridden
    if filtered:
        winner = filtered[0]
        for other in filtered[1:]:
            if other.doc_id != winner.doc_id and other.doc_id not in noted_superseded:
                if (other.authority_level > winner.authority_level) or (
                    other.authority_level == winner.authority_level
                    and _date_to_int(other.effective_date) < _date_to_int(winner.effective_date)
                ):
                    notes.append(
                        f"{winner.doc_id} (level {winner.authority_level}, {winner.effective_date}) "
                        f"takes precedence over {other.doc_id} "
                        f"(level {other.authority_level}, {other.effective_date})."
                    )
                    noted_superseded.add(other.doc_id)

    # 5. Detect unresolved conflict: different docs tied at the exact same top priority & date
    conflict_flagged = False
    if len(filtered) >= 2:
        top = filtered[0]
        tied_others = [
            c
            for c in filtered[1:]
            if c.doc_id != top.doc_id
            and c.authority_level == top.authority_level
            and c.effective_date == top.effective_date
        ]
        if tied_others:
            conflict_flagged = True
            other_ids = ", ".join(sorted({c.doc_id for c in tied_others}))
            notes.append(
                f"Multiple equal-authority documents matched ({top.doc_id} and {other_ids}) "
                f"effective {top.effective_date}; verify whether their rules disagree."
            )

    return RetrievalResult(chunks=filtered, superseded_notes=notes, conflict_flagged=conflict_flagged)


def search_policies(
    query: str,
    as_of_date: str | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    chroma_path: str | Path | None = None,
) -> RetrievalResult:
    """Query ChromaDB and return precedence-resolved policy chunks."""
    collection = get_chroma_collection(chroma_path)
    total = collection.count()
    if total == 0:
        return RetrievalResult()

    k = min(top_k or settings.top_k_retrieval, total)
    threshold = min_score if min_score is not None else settings.min_relevance_score

    model = get_embedding_model()
    query_vec = model.encode([query], normalize_embeddings=True).tolist()

    raw = collection.query(
        query_embeddings=query_vec,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    candidates: list[RetrievedChunk] = []
    for text, meta, dist in zip(docs, metas, dists):
        similarity = 1.0 - float(dist)
        if similarity < threshold:
            continue
        candidates.append(
            RetrievedChunk(
                text=text,
                doc_id=str(meta.get("doc_id", "unknown")),
                doc_name=str(meta.get("doc_name", "Unknown Document")),
                page=int(meta.get("page", 1)),
                authority_level=int(meta.get("authority_level", 3)),
                effective_date=str(meta.get("effective_date", "")),
                supersedes=str(meta.get("supersedes", "")),
                score=round(similarity, 4),
            )
        )

    return resolve_precedence(candidates, as_of_date=as_of_date)

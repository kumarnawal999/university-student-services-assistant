"""CLI script for batch-ingesting policy documents from data/docs/."""

import argparse
import json
from pathlib import Path

from app.config import settings
from app.ingestion import ingest_file


def ingest_from_manifest(docs_dir: Path) -> int:
    """Ingest all documents declared in docs_dir/docs_meta.json."""
    manifest_path = docs_dir / "docs_meta.json"
    if not manifest_path.exists():
        print(f"No manifest found at {manifest_path}. Create docs_meta.json or use the Streamlit UI.")
        return 0

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    count = 0
    for item in entries:
        file_path = docs_dir / item["filename"]
        if not file_path.exists():
            print(f"Skipping missing file: {file_path}")
            continue
        result = ingest_file(
            file_path=file_path,
            doc_id=item["doc_id"],
            doc_name=item["doc_name"],
            authority_level=int(item["authority_level"]),
            effective_date=item["effective_date"],
            supersedes=item.get("supersedes", ""),
        )
        print(f"Indexed {result.doc_id}: {result.chunks_indexed} chunks from {result.pages_processed} pages.")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest university policy PDFs into ChromaDB.")
    parser.add_argument("--dir", default=settings.docs_dir, help="Directory containing PDFs and docs_meta.json")
    args = parser.parse_args()
    ingest_from_manifest(Path(args.dir))


if __name__ == "__main__":
    main()

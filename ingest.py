"""Ingest PDFs from the command line (same pipeline as POST /ingest).

    python ingest.py test_file.pdf
    python ingest.py docs/*.pdf
"""

import sys

import db
import pipeline
from cache import AnswerCache


def main(paths):
    if not paths:
        sys.exit(__doc__)
    db.init_schema()
    total = 0
    for path in paths:
        try:
            n = pipeline.ingest_pdf(path)
            print(f"{path}: {n} chunks stored")
            total += n
        except (ValueError, FileNotFoundError) as e:
            print(f"{path}: skipped ({e})")
    AnswerCache().invalidate()
    print(f"Done: {total} chunks from {len(paths)} file(s)")


if __name__ == "__main__":
    main(sys.argv[1:])

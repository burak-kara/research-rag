"""Shared, cached Docling converter (imported lazily: loading it is slow)."""
from functools import lru_cache


@lru_cache(maxsize=1)
def get_converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()

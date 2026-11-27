"""Shared, cached Docling converter (imported lazily: loading it is slow)."""
from functools import lru_cache


@lru_cache(maxsize=1)
def get_converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


class ConversionFailed(Exception):
    pass


def checked_document(result):
    """The converted document, or ConversionFailed with Docling's errors when the status is not success."""
    if result.status != "success":  # ConversionStatus is a str enum
        errors = "; ".join(" ".join(e.error_message.split()) for e in result.errors) or "no error details"
        raise ConversionFailed(f"Docling conversion {result.status.value}: {errors}")
    return result.document

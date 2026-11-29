from typing import Literal

from pydantic import Field

from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import BasePDFLoader


class PyMuPDFConfig(ComponentConfig):
    # No password setting: a password belongs to one file, not to a whole KB.
    extract_tables: Literal["markdown", "html", "csv"] | None = Field(
        None, description="Also extract tables in this format (none = plain text only)."
    )


@register("loader", "pymupdf")
class PyMuPDFDocumentLoader(BasePDFLoader):
    """PyMuPDF: fast, good text extraction, can extract tables (default)."""

    display_name = "PyMuPDF"
    provider = "pymupdf"
    is_default = True
    Config = PyMuPDFConfig

    def __init__(self, file_path: str, **config):
        cfg = self.Config(**config)
        from langchain_community.document_loaders import PyMuPDFLoader

        self.file_path = file_path
        self.config = cfg
        # mode="page" keeps one Document per page, so chunks keep page numbers.
        self.loader = PyMuPDFLoader(
            self.file_path,
            mode="page",
            extract_tables=cfg.extract_tables,
        )

    def load(self):
        """Read the PDF with PyMuPDF."""
        return self.loader.load()

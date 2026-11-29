from typing import Literal

from pydantic import Field

from ..core.component_config import ComponentConfig
from ..core.registry import register
from .base import BasePDFLoader


class PyPDFConfig(ComponentConfig):
    # No password setting: a password belongs to one file, not to a whole KB.
    extraction_mode: Literal["plain", "layout"] = Field(
        "plain", description="'layout' keeps columns and spacing closer to the page."
    )


@register("loader", "pypdf")
class PyPDFDocumentLoader(BasePDFLoader):
    """pypdf: pure-Python, slower; a fallback when PyMuPDF struggles."""

    display_name = "pypdf"
    provider = "pypdf"
    Config = PyPDFConfig

    def __init__(self, file_path: str, **config):
        cfg = self.Config(**config)
        from langchain_community.document_loaders import PyPDFLoader

        self.file_path = file_path
        self.config = cfg
        self.loader = PyPDFLoader(
            self.file_path,
            mode="page",
            extraction_mode=cfg.extraction_mode,
        )

    def load(self):
        """Read the PDF with pypdf."""
        return self.loader.load()

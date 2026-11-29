from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.documents import Document

from ..core.component_config import ComponentConfig


class BasePDFLoader(ABC):
    """Contract that every document loader must follow.

    Subclasses wrap one parsing library and are registered with
    @register("loader", "<name>"). They are built per file:
    build("loader", {"name": ..., "params": config}, file_path=...).
    """

    name: str = "base"
    display_name: ClassVar[str] = ""
    provider: ClassVar[str | None] = None
    file_types: ClassVar[tuple[str, ...]] = ("pdf",)
    is_default: ClassVar[bool] = False
    Config: ClassVar[type[ComponentConfig]] = ComponentConfig

    @abstractmethod
    def load(self) -> list[Document]:
        """Read the file.

        Returns:
            One Document per page, with "source" and "page" in metadata.
        """
        ...

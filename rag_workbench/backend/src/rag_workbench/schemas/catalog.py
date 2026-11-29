from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ComponentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    key: str = Field(description="Use this value when creating a KB.")
    display_name: str
    description: str
    is_default: bool = Field(description="Pre-select this option in the KB form.")


class ComponentDetail(ComponentSummary):
    config_schema: dict[str, dict[str, Any]] = Field(
        description="Every setting the user may change: type, default, minimum/maximum or enum, required."
    )


class EmbedderSummary(ComponentSummary):
    provider: str
    model_name: str
    dimension: int
    max_tokens: int | None = Field(description="Longest text the model reads; chunks must fit in it.")


class EmbedderDetail(EmbedderSummary, ComponentDetail):
    pass


class LoaderSummary(ComponentSummary):
    file_types: list[str]


class LoaderDetail(LoaderSummary, ComponentDetail):
    pass


class SplitterSummary(ComponentSummary):
    unit: str = Field(description="What chunk_size counts: 'characters' or 'tokens'.")


class SplitterDetail(SplitterSummary, ComponentDetail):
    embedder: str | None = Field(
        None, description="The embedder the limits below were computed for (None = general limits)."
    )

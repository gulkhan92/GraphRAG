from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class SourceDocument:
    document_id: str
    title: str
    path: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class TextUnit:
    text_unit_id: str
    document_id: str
    order: int
    text: str
    summary: str
    start_word: int
    end_word: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Entity:
    entity_id: str
    name: str
    entity_type: str
    description: str
    text_unit_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Relationship:
    relationship_id: str
    source_entity_id: str
    target_entity_id: str
    relation: str
    description: str
    weight: float
    text_unit_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Claim:
    claim_id: str
    subject: str
    object: str
    claim_type: str
    status: str
    evidence: str
    text_unit_id: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Community:
    community_id: str
    level: int
    entity_ids: list[str]
    relationship_ids: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class CommunitySummary:
    community_id: str
    title: str
    summary: str
    key_points: list[str]
    text_unit_ids: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class SearchResult:
    mode: str
    question: str
    answer: str
    supporting_text_units: list[dict]
    supporting_entities: list[dict]
    supporting_relationships: list[dict]
    supporting_claims: list[dict]
    supporting_communities: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)

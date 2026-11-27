"""Tunable knobs for the Part 1 pipelines."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PriorityConfig:
    categories: frozenset[str] = frozenset({"urgent", "normal", "ignore"})


@dataclass(frozen=True)
class DigestConfig:
    max_workers: int = 16        # parallel priority() calls
    body_chars: int = 600        # email body excerpt per digest item


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class EmailQAConfig:
    hop_budget: int = 3          # max searches per question
    k: int = 5                   # results per search
    body_chars: int = 1500       # email body excerpt shown to the model
    no_answer: frozenset[str] = frozenset(
        {"", "none", "null", "unknown", "n/a", "not found", "no answer"})


@dataclass(frozen=True)
class Config:
    priority: PriorityConfig = field(default_factory=PriorityConfig)
    digest: DigestConfig = field(default_factory=DigestConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    email_qa: EmailQAConfig = field(default_factory=EmailQAConfig)


CONFIG = Config()

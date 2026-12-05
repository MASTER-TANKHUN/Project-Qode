"""Execution-grounded PQR training-data pipeline.

The public surface is intentionally small.  Parsing and validation do not
execute code; execution and admission live in separate modules so callers
cannot accidentally turn a model-authored claim into evidence.
"""

from .artifact import (
    Artifact,
    Block,
    ValidationIssue,
    ValidationReport,
    parse_artifact_file,
    parse_artifacts,
    validate_artifact,
)
from .tokenization import IGNORE_INDEX, iter_training_records, tokenize_record

__all__ = [
    "Artifact",
    "Block",
    "ValidationIssue",
    "ValidationReport",
    "parse_artifact_file",
    "parse_artifacts",
    "validate_artifact",
    "IGNORE_INDEX",
    "iter_training_records",
    "tokenize_record",
]

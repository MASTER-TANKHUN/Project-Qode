"""Inference-only CoQTok-v7 serving components.

Nothing in this package adds parameters to the frozen language-model
checkpoint.  Section 15 explicitly separates the base model from serving-time
candidate policy, verification, and speculative decoding.
"""

from .adaptive_candidates import (
    AdaptiveCandidateConfig,
    AdaptiveCandidatePolicy,
    AdaptiveResult,
    ArbitrationDecision,
    Candidate,
    CandidateBatch,
    RoleSeparatedArbiter,
    Verification,
)
from .model_candidates import BeamConfig, EnumeratedBeamCandidateSource
from .model_roles import (
    GreedyTextCompleter,
    GroundedModelRefiner,
    ModelRoleArbiter,
    PromptedBlindVerifier,
)

__all__ = [
    "AdaptiveCandidateConfig",
    "AdaptiveCandidatePolicy",
    "AdaptiveResult",
    "ArbitrationDecision",
    "Candidate",
    "CandidateBatch",
    "RoleSeparatedArbiter",
    "Verification",
    "BeamConfig",
    "EnumeratedBeamCandidateSource",
    "GreedyTextCompleter",
    "GroundedModelRefiner",
    "ModelRoleArbiter",
    "PromptedBlindVerifier",
]

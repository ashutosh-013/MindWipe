"""
MindWipe: Causally Adaptive Selective Unlearning (CASU) for LLMs
"""

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

from .model import LlamaModelAdapter, ModelConfig
from .localization import (
    MechanisticLocalizer,
    ComponentCandidate,
    SensitiveEntityExtractor,
    ExtractedEntity
)
from .causal import (
    CausalValidator,
    ValidatedComponent
)
from .selective import (
    SelectiveParameterController,
    SelectiveUpdateConfig
)
from .rl import (
    PPOController,
    PPOConfig,
    LiveCASUEnv,
    CASUEnv
)
from .pipeline import (
    CASUUnlearningPipeline,
    UnlearningPipelineConfig
)
from .data import (
    TOFULoader,
    MUSELoader,
    WMDPLoader
)
from .evaluation import (
    AdversarialProbeEvaluator,
    ForgetQualityEvaluator,
    ForgetEvaluationResult,
    RetainQualityEvaluator,
    RetainEvaluationResult,
    MinKMIAAttacker,
    MIAResult,
    RelearningResistanceEvaluator,
    RelearningResult,
    compute_ks_test,
    compute_representation_geometry,
    compute_rouge_lcs,
    compute_exact_match,
    extract_hidden_states,
)

__all__ = [
    "LlamaModelAdapter",
    "ModelConfig",
    "MechanisticLocalizer",
    "ComponentCandidate",
    "SensitiveEntityExtractor",
    "ExtractedEntity",
    "CausalValidator",
    "ValidatedComponent",
    "SelectiveParameterController",
    "SelectiveUpdateConfig",
    "PPOController",
    "PPOConfig",
    "LiveCASUEnv",
    "CASUEnv",
    "CASUUnlearningPipeline",
    "UnlearningPipelineConfig",
    "TOFULoader",
    "MUSELoader",
    "WMDPLoader",
    "ForgetQualityEvaluator",
    "ForgetEvaluationResult",
    "RetainQualityEvaluator",
    "RetainEvaluationResult",
    "MinKMIAAttacker",
    "MIAResult",
    "RelearningResistanceEvaluator",
    "RelearningResult",
    "compute_rouge_lcs",
    "compute_exact_match",
]

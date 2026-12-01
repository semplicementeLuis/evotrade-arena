"""Heterogeneous bot breeds, batched PyTorch evaluators, and genetic operators."""

from __future__ import annotations

from evotrade.breeds.base import (
    F_STATE,
    BaseAgentMixin,
    aggregate_indicator_usage,
    encode_agent_state,
    encode_agent_states_batch,
    enforce_timing_decision,
    postprocess_decision_scalar,
    postprocess_decisions_batch,
)
from evotrade.breeds.genome_ops import (
    crossover,
    crossover_genomes,
    genome_hash,
    mutate_genome,
    mutate_large,
    mutate_small,
    random_genome,
)
from evotrade.breeds.gp_tree import (
    GeneticProgrammingTree,
    GPTreeEvaluator,
    anti_bloat_penalty,
    complexity_penalty,
    compute_bloat_penalty,
)
from evotrade.breeds.hybrid_ensemble import HybridEnsemble, HybridEnsembleEvaluator
from evotrade.breeds.linear_logistic import LinearLogisticEvaluator, LinearLogisticScorer
from evotrade.breeds.mixture_of_experts import MixtureOfExperts, MixtureOfExpertsEvaluator
from evotrade.breeds.neural_neat import NeuralNEAT, NeuralNEATEvaluator
from evotrade.breeds.registry import (
    AGENT_CLASSES,
    EVALUATOR_CLASSES,
    BreedRegistry,
    create_agent,
    create_evaluator,
    get_evaluator,
    random_agent,
)
from evotrade.breeds.rule_specialist import RuleBasedSpecialist, RuleSpecialistEvaluator

__all__ = [
    "AGENT_CLASSES",
    "BaseAgentMixin",
    "BreedRegistry",
    "EVALUATOR_CLASSES",
    "F_STATE",
    "GPTreeEvaluator",
    "GeneticProgrammingTree",
    "HybridEnsemble",
    "HybridEnsembleEvaluator",
    "LinearLogisticEvaluator",
    "LinearLogisticScorer",
    "MixtureOfExperts",
    "MixtureOfExpertsEvaluator",
    "NeuralNEAT",
    "NeuralNEATEvaluator",
    "RuleBasedSpecialist",
    "RuleSpecialistEvaluator",
    "aggregate_indicator_usage",
    "anti_bloat_penalty",
    "complexity_penalty",
    "compute_bloat_penalty",
    "create_agent",
    "create_evaluator",
    "crossover",
    "crossover_genomes",
    "encode_agent_state",
    "encode_agent_states_batch",
    "enforce_timing_decision",
    "genome_hash",
    "get_evaluator",
    "mutate_genome",
    "mutate_large",
    "mutate_small",
    "postprocess_decision_scalar",
    "postprocess_decisions_batch",
    "random_agent",
    "random_genome",
]

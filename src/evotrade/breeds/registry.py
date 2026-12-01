"""Registry and factory helpers for all 6 heterogeneous agent breeds and evaluators."""

from __future__ import annotations

from typing import Any

import torch

from evotrade.breeds.genome_ops import random_genome
from evotrade.breeds.gp_tree import GeneticProgrammingTree, GPTreeEvaluator
from evotrade.breeds.hybrid_ensemble import HybridEnsemble, HybridEnsembleEvaluator
from evotrade.breeds.linear_logistic import LinearLogisticEvaluator, LinearLogisticScorer
from evotrade.breeds.mixture_of_experts import MixtureOfExperts, MixtureOfExpertsEvaluator
from evotrade.breeds.neural_neat import NeuralNEAT, NeuralNEATEvaluator
from evotrade.breeds.rule_specialist import RuleBasedSpecialist, RuleSpecialistEvaluator
from evotrade.core.config import BreedsConfig, resolve_torch_device
from evotrade.core.interfaces import BaseAgent, BatchedBreedEvaluator
from evotrade.core.types import BreedType

AGENT_CLASSES: dict[BreedType, type[Any]] = {
    BreedType.LINEAR_LOGISTIC: LinearLogisticScorer,
    BreedType.GP_TREE: GeneticProgrammingTree,
    BreedType.NEURAL_NEAT: NeuralNEAT,
    BreedType.MIXTURE_OF_EXPERTS: MixtureOfExperts,
    BreedType.RULE_SPECIALIST: RuleBasedSpecialist,
    BreedType.HYBRID_ENSEMBLE: HybridEnsemble,
}

EVALUATOR_CLASSES: dict[BreedType, type[Any]] = {
    BreedType.LINEAR_LOGISTIC: LinearLogisticEvaluator,
    BreedType.GP_TREE: GPTreeEvaluator,
    BreedType.NEURAL_NEAT: NeuralNEATEvaluator,
    BreedType.MIXTURE_OF_EXPERTS: MixtureOfExpertsEvaluator,
    BreedType.RULE_SPECIALIST: RuleSpecialistEvaluator,
    BreedType.HYBRID_ENSEMBLE: HybridEnsembleEvaluator,
}


def _resolve_breed(breed: BreedType | str) -> BreedType:
    return breed if isinstance(breed, BreedType) else BreedType(str(breed))


def _coerce_device(device: torch.device | str) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return resolve_torch_device("auto")
    if device == "cpu":
        return resolve_torch_device("cpu")
    if device == "mps":
        return resolve_torch_device("mps")
    if device == "cuda":
        return resolve_torch_device("cuda")
    return torch.device(device)


def create_agent(
    breed: BreedType | str,
    bot_id: str,
    seed: int = 42,
    genome: dict[str, Any] | None = None,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> BaseAgent:
    """Instantiate a single BaseAgent for the requested breed."""
    b_type = _resolve_breed(breed)
    cfg = config or BreedsConfig()
    g = (
        genome
        if genome is not None
        else random_genome(b_type, seed=seed, config=cfg, num_features=num_features)
    )
    cls = AGENT_CLASSES[b_type]
    agent: BaseAgent = cls.from_genome(bot_id=bot_id, genome=g, seed=seed, config=cfg)
    return agent


def random_agent(
    breed: BreedType | str,
    bot_id: str,
    seed: int = 42,
    config: BreedsConfig | None = None,
    num_features: int | None = None,
) -> BaseAgent:
    """Instantiate a random BaseAgent for the requested breed and seed."""
    return create_agent(
        breed=breed,
        bot_id=bot_id,
        seed=seed,
        genome=None,
        config=config,
        num_features=num_features,
    )


def create_evaluator(
    breed: BreedType | str,
    device: torch.device | str = "cpu",
    config: BreedsConfig | None = None,
) -> BatchedBreedEvaluator:
    """Instantiate a BatchedBreedEvaluator on the target PyTorch device."""
    b_type = _resolve_breed(breed)
    dev = _coerce_device(device)
    cfg = config or BreedsConfig()
    cls = EVALUATOR_CLASSES[b_type]
    evaluator: BatchedBreedEvaluator = cls(device=dev, config=cfg)
    return evaluator


get_evaluator = create_evaluator


class BreedRegistry:
    """Object-oriented registry facade for M3/M4 dynamic breed resolution."""

    def __init__(self, config: BreedsConfig | None = None) -> None:
        self.config = config or BreedsConfig()

    def all_breeds(self) -> tuple[BreedType, ...]:
        return tuple(self.config.enabled_breeds)

    def create_agent(
        self,
        breed: BreedType | str,
        bot_id: str,
        seed: int = 42,
        genome: dict[str, Any] | None = None,
        num_features: int | None = None,
    ) -> BaseAgent:
        return create_agent(
            breed=breed,
            bot_id=bot_id,
            seed=seed,
            genome=genome,
            config=self.config,
            num_features=num_features,
        )

    def random_agent(
        self,
        breed: BreedType | str,
        bot_id: str,
        seed: int = 42,
        num_features: int | None = None,
    ) -> BaseAgent:
        return random_agent(
            breed=breed,
            bot_id=bot_id,
            seed=seed,
            config=self.config,
            num_features=num_features,
        )

    def create_evaluator(
        self,
        breed: BreedType | str,
        device: torch.device | str = "cpu",
    ) -> BatchedBreedEvaluator:
        return create_evaluator(breed=breed, device=device, config=self.config)

    def get_evaluator(
        self,
        breed: BreedType | str,
        device: torch.device | str = "cpu",
    ) -> BatchedBreedEvaluator:
        return create_evaluator(breed=breed, device=device, config=self.config)

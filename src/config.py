"""Typed configuration schema and YAML loader for pilot experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PrecisionDtype = Literal["fp16", "bf16", "fp32"]
LoraBiasMode = Literal["none", "all", "lora_only"]
ExperimentMethod = Literal["static_lora", "adalora", "dynamic_lora"]
ExpAvgSqInitMode = Literal["mean", "zero"]

_VALID_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp32"})
_VALID_BIAS_MODES: frozenset[str] = frozenset({"none", "all", "lora_only"})
_VALID_METHODS: frozenset[str] = frozenset({"static_lora", "adalora", "dynamic_lora"})
_VALID_EXP_AVG_SQ_MODES: frozenset[str] = frozenset({"mean", "zero"})


@dataclass(frozen=True)
class ModelConfig:
    """Base model and precision configuration."""

    name: str
    base_dtype: PrecisionDtype
    adapter_dtype: PrecisionDtype
    seed: int
    seeds: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("model.name must be a non-empty string.")
        if self.base_dtype not in _VALID_DTYPES:
            raise ValueError(f"Unsupported model.base_dtype: {self.base_dtype!r}")
        if self.adapter_dtype not in _VALID_DTYPES:
            raise ValueError(f"Unsupported model.adapter_dtype: {self.adapter_dtype!r}")
        if self.seed < 0:
            raise ValueError(f"model.seed must be >= 0, got {self.seed}.")
        if not self.seeds:
            object.__setattr__(self, "seeds", (self.seed,))
        elif any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in self.seeds):
            raise ValueError(f"model.seeds must contain non-negative ints, got {self.seeds!r}.")


@dataclass(frozen=True)
class DatasetConfig:
    """SFT pilot dataset split and preprocessing configuration."""

    name: str
    train_size: int
    val_size: int
    test_size: int
    max_seq_len: int
    deduplicate: bool
    loss_mask_assistant_only: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("dataset.name must be a non-empty string.")
        for field_name in ("train_size", "val_size", "test_size", "max_seq_len"):
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(f"dataset.{field_name} must be > 0, got {value}.")


@dataclass(frozen=True)
class LoraBaseConfig:
    """Shared LoRA targeting and scaling configuration."""

    target_modules: tuple[str, ...]
    dropout: float
    bias: LoraBiasMode
    constant_scaling: float

    def __post_init__(self) -> None:
        if not self.target_modules or any(not m.strip() for m in self.target_modules):
            raise ValueError("lora.target_modules must be a non-empty list of module names.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"lora.dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.bias not in _VALID_BIAS_MODES:
            raise ValueError(f"Unsupported lora.bias: {self.bias!r}")
        if self.constant_scaling <= 0.0:
            raise ValueError(
                f"lora.constant_scaling must be > 0.0, got {self.constant_scaling}."
            )


@dataclass(frozen=True)
class ExperimentSpec:
    """Single experiment variant inside the pilot matrix."""

    name: str
    method: ExperimentMethod
    lora_alpha: float
    r: int | None = None
    init_r: int | None = None
    target_r: int | None = None
    constant_scaling: float | None = None
    mutation_step_fraction: float | None = None
    exp_avg_sq_init_mode: ExpAvgSqInitMode = "mean"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("experiment name must be a non-empty string.")
        if self.method not in _VALID_METHODS:
            raise ValueError(f"Unsupported experiment method for {self.name!r}: {self.method!r}")
        if self.lora_alpha <= 0.0:
            raise ValueError(f"experiment {self.name!r}: lora_alpha must be > 0.0.")
        if self.exp_avg_sq_init_mode not in _VALID_EXP_AVG_SQ_MODES:
            raise ValueError(
                f"experiment {self.name!r}: invalid exp_avg_sq_init_mode "
                f"{self.exp_avg_sq_init_mode!r}."
            )

        if self.method == "static_lora":
            if self.r is None or self.r <= 0:
                raise ValueError(f"static_lora experiment {self.name!r} requires r > 0.")
        elif self.method == "adalora":
            if self.init_r is None or self.init_r <= 0:
                raise ValueError(f"adalora experiment {self.name!r} requires init_r > 0.")
            if self.target_r is None or self.target_r <= 0:
                raise ValueError(f"adalora experiment {self.name!r} requires target_r > 0.")
            if self.init_r < self.target_r:
                raise ValueError(
                    f"adalora experiment {self.name!r} requires init_r >= target_r."
                )
        elif self.method == "dynamic_lora":
            if self.init_r is None or self.init_r <= 0:
                raise ValueError(f"dynamic_lora experiment {self.name!r} requires init_r > 0.")
            if self.target_r is None or self.target_r <= 0:
                raise ValueError(f"dynamic_lora experiment {self.name!r} requires target_r > 0.")
            if self.target_r <= self.init_r:
                raise ValueError(
                    f"dynamic_lora experiment {self.name!r} requires target_r > init_r."
                )
            if self.mutation_step_fraction is None or not (
                0.0 < self.mutation_step_fraction < 1.0
            ):
                raise ValueError(
                    f"dynamic_lora experiment {self.name!r} requires "
                    "0.0 < mutation_step_fraction < 1.0."
                )
            if self.constant_scaling is not None:
                if self.constant_scaling <= 0.0:
                    raise ValueError(
                        f"dynamic_lora experiment {self.name!r} requires constant_scaling > 0.0."
                    )
                implied_scaling = self.lora_alpha / self.init_r
                if not math.isclose(implied_scaling, self.constant_scaling, rel_tol=1e-6):
                    raise ValueError(
                        f"dynamic_lora experiment {self.name!r}: lora_alpha / init_r "
                        f"({implied_scaling}) does not match constant_scaling "
                        f"({self.constant_scaling})."
                    )


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoint schedule and relative output directory."""

    milestones: tuple[str, ...]
    output_dir: Path

    def __post_init__(self) -> None:
        if not self.milestones or any(not m.strip() for m in self.milestones):
            raise ValueError("checkpoints.milestones must be a non-empty list.")
        if self.output_dir.is_absolute():
            raise ValueError(
                f"checkpoints.output_dir must be relative for portability, got {self.output_dir}."
            )


@dataclass(frozen=True)
class TrainingConfig:
    """Optional training schedule defaults declared in YAML."""

    epochs: int = 3

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"training.epochs must be > 0, got {self.epochs}.")


@dataclass(frozen=True)
class PilotConfig:
    """Top-level validated pilot experiment configuration."""

    model: ModelConfig
    dataset: DatasetConfig
    lora: LoraBaseConfig
    experiments: dict[str, ExperimentSpec]
    checkpoints: CheckpointConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        if not self.experiments:
            raise ValueError("experiments must contain at least one experiment spec.")


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping for section {section!r}, got {type(raw).__name__}.")
    return raw


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected int for {field_name}, got {value!r}.")
    return value


def _require_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected float for {field_name}, got {value!r}.")
    return float(value)


def _require_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected str for {field_name}, got {value!r}.")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool for {field_name}, got {value!r}.")
    return value


def load_pilot_config(path: Path | str) -> PilotConfig:
    """Load and validate a pilot YAML configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _require_mapping(raw_data, "root")

    raw_model = _require_mapping(root.get("model"), "model")
    raw_seeds = raw_model.get("seeds")
    if raw_seeds is None:
        parsed_seeds: tuple[int, ...] = ()
    else:
        if not isinstance(raw_seeds, list) or not raw_seeds:
            raise ValueError("model.seeds must be a non-empty list of integers.")
        parsed_seeds = tuple(
            _require_int(item, f"model.seeds[{idx}]") for idx, item in enumerate(raw_seeds)
        )
    model = ModelConfig(
        name=_require_str(raw_model.get("name"), "model.name"),
        base_dtype=_require_str(raw_model.get("base_dtype"), "model.base_dtype"),  # type: ignore[arg-type]
        adapter_dtype=_require_str(raw_model.get("adapter_dtype"), "model.adapter_dtype"),  # type: ignore[arg-type]
        seed=_require_int(raw_model.get("seed"), "model.seed"),
        seeds=parsed_seeds,
    )

    raw_dataset = _require_mapping(root.get("dataset"), "dataset")
    dataset = DatasetConfig(
        name=_require_str(raw_dataset.get("name"), "dataset.name"),
        train_size=_require_int(raw_dataset.get("train_size"), "dataset.train_size"),
        val_size=_require_int(raw_dataset.get("val_size"), "dataset.val_size"),
        test_size=_require_int(raw_dataset.get("test_size"), "dataset.test_size"),
        max_seq_len=_require_int(raw_dataset.get("max_seq_len"), "dataset.max_seq_len"),
        deduplicate=_require_bool(raw_dataset.get("deduplicate"), "dataset.deduplicate"),
        loss_mask_assistant_only=_require_bool(
            raw_dataset.get("loss_mask_assistant_only"), "dataset.loss_mask_assistant_only"
        ),
    )

    raw_lora = _require_mapping(root.get("lora"), "lora")
    raw_targets = raw_lora.get("target_modules")
    if not isinstance(raw_targets, list) or not all(isinstance(x, str) for x in raw_targets):
        raise ValueError("lora.target_modules must be a list of strings.")
    lora = LoraBaseConfig(
        target_modules=tuple(raw_targets),
        dropout=_require_float(raw_lora.get("dropout"), "lora.dropout"),
        bias=_require_str(raw_lora.get("bias"), "lora.bias"),  # type: ignore[arg-type]
        constant_scaling=_require_float(raw_lora.get("constant_scaling"), "lora.constant_scaling"),
    )

    raw_experiments = _require_mapping(root.get("experiments"), "experiments")
    experiments: dict[str, ExperimentSpec] = {}
    for exp_name, raw_spec in raw_experiments.items():
        spec_map = _require_mapping(raw_spec, f"experiments.{exp_name}")
        experiments[exp_name] = ExperimentSpec(
            name=_require_str(exp_name, "experiments.<name>"),
            method=_require_str(spec_map.get("method"), f"experiments.{exp_name}.method"),  # type: ignore[arg-type]
            lora_alpha=_require_float(
                spec_map.get("lora_alpha"), f"experiments.{exp_name}.lora_alpha"
            ),
            r=(
                _require_int(spec_map["r"], f"experiments.{exp_name}.r")
                if "r" in spec_map and spec_map["r"] is not None
                else None
            ),
            init_r=(
                _require_int(spec_map["init_r"], f"experiments.{exp_name}.init_r")
                if "init_r" in spec_map and spec_map["init_r"] is not None
                else None
            ),
            target_r=(
                _require_int(spec_map["target_r"], f"experiments.{exp_name}.target_r")
                if "target_r" in spec_map and spec_map["target_r"] is not None
                else None
            ),
            constant_scaling=(
                _require_float(
                    spec_map["constant_scaling"], f"experiments.{exp_name}.constant_scaling"
                )
                if "constant_scaling" in spec_map and spec_map["constant_scaling"] is not None
                else None
            ),
            mutation_step_fraction=(
                _require_float(
                    spec_map["mutation_step_fraction"],
                    f"experiments.{exp_name}.mutation_step_fraction",
                )
                if "mutation_step_fraction" in spec_map
                and spec_map["mutation_step_fraction"] is not None
                else None
            ),
            exp_avg_sq_init_mode=(
                _require_str(
                    spec_map["exp_avg_sq_init_mode"],
                    f"experiments.{exp_name}.exp_avg_sq_init_mode",
                )  # type: ignore[arg-type]
                if "exp_avg_sq_init_mode" in spec_map
                and spec_map["exp_avg_sq_init_mode"] is not None
                else "mean"
            ),
        )

    raw_ckpt = _require_mapping(root.get("checkpoints"), "checkpoints")
    raw_milestones = raw_ckpt.get("milestones")
    if not isinstance(raw_milestones, list) or not all(isinstance(x, str) for x in raw_milestones):
        raise ValueError("checkpoints.milestones must be a list of strings.")
    checkpoints = CheckpointConfig(
        milestones=tuple(raw_milestones),
        output_dir=Path(_require_str(raw_ckpt.get("output_dir"), "checkpoints.output_dir")),
    )

    raw_training = root.get("training")
    if raw_training is None:
        training = TrainingConfig()
    else:
        training_map = _require_mapping(raw_training, "training")
        training = TrainingConfig(
            epochs=(
                _require_int(training_map["epochs"], "training.epochs")
                if "epochs" in training_map and training_map["epochs"] is not None
                else 3
            ),
        )

    return PilotConfig(
        model=model,
        dataset=dataset,
        lora=lora,
        experiments=experiments,
        checkpoints=checkpoints,
        training=training,
    )

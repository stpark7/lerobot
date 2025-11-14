# CLAUDE.md - LeRobot Codebase Guide for AI Assistants

**Last Updated:** 2025-11-14
**Version:** 0.4.1
**Repository:** https://github.com/huggingface/lerobot

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Codebase Structure](#codebase-structure)
3. [Key Concepts and Architecture](#key-concepts-and-architecture)
4. [Development Workflows](#development-workflows)
5. [Testing and Quality Standards](#testing-and-quality-standards)
6. [Common Tasks Guide](#common-tasks-guide)
7. [Important Conventions](#important-conventions)
8. [Critical Things to Know](#critical-things-to-know)
9. [File Reference](#file-reference)

---

## Project Overview

**LeRobot** is a state-of-the-art PyTorch library for real-world robotics developed by Hugging Face. It provides:

- **Imitation Learning Policies** (ACT, Diffusion, VQBeT, etc.)
- **Reinforcement Learning** (SAC, TDMPC)
- **Vision-Language-Action Models** (SmolVLA, Gr00t, PI)
- **Real Robot Support** (SO100/SO101, Koch, HopeJR, LeKiwi, Reachy2)
- **Simulation Environments** (Aloha, PushT, Libero, MetaWorld)
- **Dataset Management** with HuggingFace Hub integration
- **Hardware Control** for cameras, motors, and teleoperation

**Key Goals:**
- Lower barrier to entry for robotics research
- Enable sharing of datasets and pretrained models
- Support real-world deployment on affordable robots
- Maintain research-grade quality and flexibility

---

## Codebase Structure

### Root Directory Layout

```
lerobot/
├── src/lerobot/              # Main source code
├── tests/                    # Comprehensive test suite
├── examples/                 # Tutorial and example scripts
├── docs/                     # Documentation (Sphinx)
├── docker/                   # Docker configurations
├── benchmarks/               # Performance benchmarks
├── media/                    # Media assets (images, videos)
├── .github/                  # CI/CD workflows
├── pyproject.toml            # Project configuration
├── README.md                 # Main documentation
├── CONTRIBUTING.md           # Contribution guidelines
├── CODE_OF_CONDUCT.md        # Community standards
└── CLAUDE.md                 # This file
```

### Main Package Structure (`src/lerobot/`)

```
lerobot/
├── policies/                 # Policy implementations (ACT, Diffusion, etc.)
│   ├── act/                  # Action Chunking Transformers
│   ├── diffusion/            # Diffusion Policy
│   ├── tdmpc/                # Temporal Difference MPC
│   ├── vqbet/                # Vector Quantized BeT
│   ├── sac/                  # Soft Actor-Critic
│   ├── pi/                   # Physical Intelligence policies
│   ├── smolvla/              # Vision-Language-Action model
│   ├── groot/                # Gr00t VLA policy
│   ├── pretrained.py         # Base pretrained policy class
│   └── factory.py            # Policy factory functions
│
├── datasets/                 # Dataset management
│   ├── lerobot_dataset.py    # Main dataset class
│   ├── dataset_tools.py      # Dataset manipulation utilities
│   ├── compute_stats.py      # Statistics computation
│   ├── factory.py            # Dataset factory
│   └── utils/                # Dataset utilities
│
├── envs/                     # Simulation environments
│   ├── aloha.py              # ALOHA environment
│   ├── pusht.py              # PushT environment
│   ├── libero.py             # Libero benchmarks
│   └── factory.py            # Environment factory
│
├── robots/                   # Real robot implementations
│   ├── koch.py               # Koch robot (single/bimanual)
│   ├── so100.py              # SO100/SO101 robot
│   ├── hopejr.py             # HopeJR humanoid arm
│   ├── lekiwi.py             # LeKiwi mobile platform
│   └── reachy2.py            # Reachy2 robot
│
├── teleoperators/            # Teleoperation interfaces
│   ├── keyboard.py           # Keyboard teleoperation
│   ├── gamepad.py            # Gamepad teleoperation
│   └── phone.py              # Phone-based teleoperation
│
├── cameras/                  # Camera interfaces
│   ├── opencv.py             # OpenCV camera
│   ├── intelrealsense.py     # RealSense camera
│   └── utils.py              # Camera utilities
│
├── motors/                   # Motor control
│   ├── dynamixel.py          # Dynamixel motors
│   ├── feetech.py            # Feetech motors
│   └── utils.py              # Motor utilities
│
├── processor/                # Data preprocessing/postprocessing
│   ├── pipeline.py           # Processor pipeline orchestration
│   ├── normalize_processor.py
│   ├── observation_processor.py
│   ├── device_processor.py
│   └── batch_processor.py
│
├── configs/                  # Configuration dataclasses
│   ├── train.py              # Training pipeline config
│   ├── policies.py           # Policy configs
│   ├── default.py            # Default configurations
│   └── types.py              # Type definitions
│
├── scripts/                  # CLI entry points
│   ├── lerobot_train.py      # Training script
│   ├── lerobot_eval.py       # Evaluation script
│   ├── lerobot_record.py     # Recording demonstrations
│   ├── lerobot_replay.py     # Replaying episodes
│   └── ...                   # 15+ CLI scripts
│
├── utils/                    # Utilities
│   ├── constants.py          # Global constants
│   ├── hub.py                # HuggingFace Hub utilities
│   └── ...
│
├── optim/                    # Optimizers and schedulers
├── rl/                       # RL utilities
├── async_inference/          # Async inference (gRPC)
├── transport/                # gRPC transport layer
├── model/                    # Model utilities (kinematics)
└── templates/                # Model card templates
```

---

## Key Concepts and Architecture

### 1. Policy Architecture

**Every policy follows a consistent three-file structure:**

```
policies/<policy_name>/
├── configuration_<policy>.py   # Config dataclass (inherits PreTrainedConfig)
├── modeling_<policy>.py        # PyTorch model (inherits PreTrainedPolicy)
└── processor_<policy>.py       # Pre/post-processing pipeline
```

**Base Classes:**
- `PreTrainedConfig` (from transformers) - Configuration base class
- `PreTrainedPolicy` (custom) - Model base class with HubMixin
- `Processor` - Data transformation base class

**Policy Registration Pattern:**
```python
@PreTrainedConfig.register_subclass("act")
class ACTConfig(PreTrainedConfig):
    name = "act"
```

### 2. Dataset Format: LeRobotDataset

**Hybrid Storage Approach:**
- **Videos:** MP4 format (10-50x compression vs raw images)
- **States/Actions:** Parquet files (columnar storage)
- **Metadata:** JSON/JSONL files
- **Statistics:** SafeTensors format

**Directory Structure:**
```
dataset_name/
├── data/
│   └── chunk-*.parquet       # Episode data
├── videos/
│   └── chunk-*.mp4           # Camera frames
└── meta/
    ├── info.json             # Dataset metadata
    ├── episodes.jsonl        # Episode information
    ├── tasks.jsonl           # Task descriptions
    └── stats.safetensors     # Normalization statistics
```

**Key Features:**
- Automatic HuggingFace Hub sync
- Temporal querying via `delta_timestamps`
- Episode-aware sampling
- On-the-fly video frame extraction
- Automatic statistics computation

**Dataset Constants (from `utils/constants.py`):**
```python
OBS_STATE = "observation.state"          # Robot joint positions
OBS_IMAGE = "observation.image"          # Camera images
ACTION = "action"                        # Robot actions
REWARD = "next.reward"                   # RL rewards
DONE = "next.done"                       # Episode termination
SUCCESS = "next.success"                 # Task success
```

### 3. Temporal Querying System

**Delta Timestamps** allow loading observation history and action futures:

```python
delta_timestamps = {
    "observation.image": [-1.0, -0.5, 0],     # Load 3 frames: 1s ago, 0.5s ago, current
    "observation.state": [0],                  # Load current state only
    "action": [0, 0.02, 0.04, 0.06, 0.08],    # Load 5 future actions
}

dataset = LeRobotDataset(
    repo_id="lerobot/aloha_static_coffee",
    delta_timestamps=delta_timestamps,
)
```

**Policy-Driven Loading:**
Policies define what they need via properties:
```python
@property
def observation_delta_indices(self):
    return None  # Load current frame only

@property
def action_delta_indices(self):
    return list(range(self.config.chunk_size))  # Load action chunks
```

### 4. Configuration System (draccus)

**Configuration Framework:**
LeRobot uses **draccus** (dataclass-based argument parsing) instead of YAML/Hydra.

**Main Config Hierarchy:**
```python
@dataclass
class TrainPipelineConfig:
    dataset: DatasetConfig                    # Dataset configuration
    env: EnvConfig | None = None              # Environment (for RL)
    policy: PreTrainedConfig                  # Policy config (subclass)
    optimizer: OptimizerConfig                # Optimizer config
    scheduler: LRSchedulerConfig              # LR scheduler config
    eval: EvalConfig                          # Evaluation config
    wandb: WandBConfig                        # Weights & Biases config
    training: TrainingConfig                  # Training hyperparameters
    device: str = "cuda"                      # Device
    seed: int = 1337                          # Random seed
```

**Loading Configs:**
```bash
# From HuggingFace Hub
lerobot-train --config_path=lerobot/diffusion_pusht

# From local JSON
lerobot-train --config_path=./configs/my_config.json

# Via CLI overrides
lerobot-train policy.type=act policy.chunk_size=100 training.batch_size=32
```

### 5. Feature Type System

**All inputs/outputs are explicitly typed:**

```python
class FeatureType(str, Enum):
    STATE = "STATE"          # Robot proprioceptive state (joint positions, etc.)
    VISUAL = "VISUAL"        # Camera images, depth maps
    ENV = "ENV"              # Environment state
    ACTION = "ACTION"        # Robot actions (target positions, velocities)
    REWARD = "REWARD"        # RL rewards
    LANGUAGE = "LANGUAGE"    # Language instructions (for VLA models)
```

**Policy Feature Specification:**
```python
input_features = {
    "observation.state": PolicyFeature(
        type=FeatureType.STATE,
        shape=(14,),  # 14 joint positions
    ),
    "observation.images.top": PolicyFeature(
        type=FeatureType.VISUAL,
        shape=(3, 224, 224),
    ),
}
output_features = {
    "action": PolicyFeature(
        type=FeatureType.ACTION,
        shape=(14,),
    ),
}
```

### 6. Processor Pipeline

**Modular processing chain:**
```python
preprocessor = Pipeline([
    RenameProcessor(),           # Rename keys
    ObservationProcessor(),      # Process observations
    NormalizeProcessor(),        # Normalize data
    DeviceProcessor(),           # Move to device
    BatchProcessor(),            # Batch data
])

# Forward processing
processed_batch = preprocessor.process(raw_batch)

# Reverse processing (for actions)
denormalized_actions = preprocessor.reverse(normalized_actions, ["action"])
```

**Normalization Modes:**
```python
class NormalizationMode(str, Enum):
    MIN_MAX = "MIN_MAX"          # Scale to [-1, 1]
    MEAN_STD = "MEAN_STD"        # Zero mean, unit std
    IDENTITY = "IDENTITY"         # No normalization
    QUANTILES = "QUANTILES"       # Quantile normalization
```

### 7. Factory Pattern

**All components use factories:**

```python
# Policies
from lerobot.policies.factory import make_policy, get_policy_class
policy = make_policy(cfg, dataset_meta, env_cfg)

# Datasets
from lerobot.datasets.factory import make_dataset
dataset = make_dataset(cfg)

# Environments
from lerobot.envs.factory import make_env
env = make_env(cfg)

# Optimizers
from lerobot.optim.factory import make_optimizer
optimizer = make_optimizer(cfg, policy)
```

### 8. HuggingFace Hub Integration

**All saveable components inherit `HubMixin`:**

```python
# Save locally
policy.save_pretrained("./my_checkpoint")

# Push to hub
policy.push_to_hub("username/my-awesome-policy")

# Load from hub
policy = ACTPolicy.from_pretrained("lerobot/act_aloha_coffee")
```

**Saved Files:**
```
pretrained_model/
├── config.json                      # Policy configuration
├── model.safetensors                # Model weights
├── train_config.json                # Full training config (for reproducibility)
├── policy_preprocessor.json         # Preprocessor config
└── policy_postprocessor.json        # Postprocessor config
```

---

## Development Workflows

### Setting Up Development Environment

**Using Poetry (recommended):**
```bash
# Create conda environment
conda create -y -n lerobot-dev python=3.10
conda activate lerobot-dev

# Install ffmpeg
conda install ffmpeg -c conda-forge

# Install with development dependencies
poetry sync --extras "dev test"

# Or install all extras
poetry sync --all-extras

# Setup pre-commit hooks
pre-commit install
```

**Using uv:**
```bash
# Create virtual environment
uv venv --python 3.10
source .venv/bin/activate

# Install dependencies
uv sync --all-extras

# Setup pre-commit hooks
pre-commit install
```

### Training a Policy

**Basic Training:**
```bash
lerobot-train \
    policy.type=act \
    env.name=aloha \
    env.task=AlohaInsertion-v0 \
    dataset.repo_id=lerobot/aloha_static_coffee \
    training.batch_size=32 \
    training.num_epochs=1000 \
    wandb.enable=true \
    wandb.project=lerobot \
    device=cuda
```

**Resume from Checkpoint:**
```bash
lerobot-train \
    --resume=outputs/train/2024-01-01/12-00-00_aloha_act/checkpoints/last
```

**Load Config from Hub:**
```bash
lerobot-train --config_path=lerobot/diffusion_pusht
```

### Evaluating a Policy

**Evaluate Pretrained Model:**
```bash
lerobot-eval \
    --policy.path=lerobot/act_aloha_coffee \
    --env.name=aloha \
    --env.task=AlohaInsertion-v0 \
    --num_episodes=50 \
    --device=cuda
```

**Evaluate Checkpoint:**
```bash
lerobot-eval \
    --policy.path=outputs/train/.../checkpoints/last/pretrained_model \
    --env.name=pusht \
    --num_episodes=100
```

### Working with Datasets

**Visualize Dataset:**
```bash
# From HuggingFace Hub
lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0

# From local directory
lerobot-dataset-viz \
    --repo-id lerobot/pusht \
    --root ./data \
    --mode local \
    --episode-index 0
```

**Load Dataset in Code:**
```python
from lerobot.datasets import LeRobotDataset

# From hub
dataset = LeRobotDataset("lerobot/aloha_static_coffee")

# From local
dataset = LeRobotDataset(
    repo_id="lerobot/aloha_static_coffee",
    root="./data",
)

# Access data
sample = dataset[0]  # Returns dict with tensors
print(sample.keys())  # ['observation.state', 'observation.image', 'action', ...]
```

### Recording Demonstrations

**Basic Recording:**
```bash
lerobot-record \
    --robot-type koch \
    --fps 30 \
    --repo-id username/my_dataset \
    --num-episodes 50 \
    --warmup-time-s 5 \
    --reset-time-s 5
```

**Push to Hub:**
```bash
# After recording, push dataset
huggingface-cli upload username/my_dataset ./outputs/datasets/my_dataset
```

### Creating a New Policy

**Step 1:** Create policy directory
```bash
mkdir -p src/lerobot/policies/mypolicy
touch src/lerobot/policies/mypolicy/__init__.py
```

**Step 2:** Create configuration (`configuration_mypolicy.py`)
```python
from lerobot.policies.pretrained import PreTrainedConfig

@PreTrainedConfig.register_subclass("mypolicy")
class MyPolicyConfig(PreTrainedConfig):
    name = "mypolicy"

    # Model hyperparameters
    hidden_size: int = 256
    num_layers: int = 4
```

**Step 3:** Create model (`modeling_mypolicy.py`)
```python
import torch.nn as nn
from lerobot.policies.pretrained import PreTrainedPolicy

class MyPolicy(PreTrainedPolicy):
    name = "mypolicy"

    def __init__(self, config: MyPolicyConfig):
        super().__init__(config)
        self.model = nn.Sequential(...)

    def forward(self, batch):
        # Implement forward pass
        return {"action": predicted_actions}

    def compute_loss(self, batch):
        # Implement loss computation
        return loss_dict
```

**Step 4:** Create processor (`processor_mypolicy.py`) - optional

**Step 5:** Update registries in `lerobot/__init__.py`
```python
available_policies.append("mypolicy")
available_policies_per_env["pusht"].append("mypolicy")
```

**Step 6:** Add tests in `tests/policies/test_mypolicy.py`

---

## Testing and Quality Standards

### Running Tests

**Run all tests:**
```bash
pytest tests/
```

**Run specific test file:**
```bash
pytest tests/policies/test_act.py
```

**Run with coverage:**
```bash
pytest tests/ --cov=lerobot --cov-report=html
```

**Run specific test:**
```bash
pytest tests/policies/test_act.py::test_act_policy_training -sv
```

### Test Structure

```
tests/
├── policies/                # Policy tests
│   ├── test_act.py
│   ├── test_diffusion.py
│   └── ...
├── datasets/                # Dataset tests
│   ├── test_lerobot_dataset.py
│   ├── test_compute_stats.py
│   └── ...
├── envs/                    # Environment tests
├── fixtures/                # Shared test fixtures
│   ├── cfg.py              # Configuration fixtures
│   └── dataset.py          # Dataset fixtures
└── conftest.py             # Pytest configuration
```

### Code Quality Tools

**Linting (Ruff):**
```bash
# Check code
ruff check .

# Fix automatically
ruff check --fix .

# Format code
ruff format .
```

**Pre-commit Hooks:**
```bash
# Run on staged files
pre-commit

# Run on all files
pre-commit run --all-files
```

**Type Checking (MyPy):**
```bash
mypy src/lerobot/configs/
mypy src/lerobot/envs/
```

**Security Scanning (Bandit):**
```bash
bandit -r src/lerobot/
```

### CI/CD Workflows

**GitHub Actions:**
- `fast_tests.yml` - Quick validation (on every PR)
- `full_tests.yml` - Comprehensive suite (on PR merge)
- `quality.yml` - Code quality checks (ruff, bandit, typos)
- `nightly.yml` - Nightly builds
- `security.yml` - Security scanning

**Quality Gates:**
- All tests must pass
- Ruff linting must pass
- No security vulnerabilities (Bandit)
- Type hints for new code (MyPy)

---

## Common Tasks Guide

### Task 1: Add Support for a New Dataset

**Step 1:** Convert data to LeRobotDataset format
```python
from lerobot.datasets import LeRobotDataset

# See examples/port_datasets/ for reference
dataset = LeRobotDataset.create(
    repo_id="username/my_dataset",
    root="./data",
    fps=30,
    robot_type="so100",
)

# Add episodes
for episode_idx in range(num_episodes):
    for frame in episode_frames:
        dataset.add_frame({
            "observation.state": state,
            "observation.images.cam0": image,
            "action": action,
        })
    dataset.save_episode(episode_idx)

# Compute statistics
dataset.compute_stats()

# Push to hub
dataset.push_to_hub()
```

**Step 2:** Update `lerobot/__init__.py`
```python
available_datasets_per_env["pusht"].append("username/my_dataset")
```

### Task 2: Add a New Robot

**Step 1:** Create robot class in `src/lerobot/robots/my_robot.py`
```python
from lerobot.robots.robot import Robot

class MyRobot(Robot):
    def __init__(self, config):
        super().__init__(config)
        # Initialize hardware

    def connect(self):
        # Connect to robot
        pass

    def teleop_step(self, record_data=False):
        # Get teleoperation data
        return observation, action

    def capture_observation(self):
        # Capture current state
        return observation

    def send_action(self, action):
        # Send action to robot
        pass

    def disconnect(self):
        # Cleanup
        pass
```

**Step 2:** Add configuration in `src/lerobot/configs/robot.py`

**Step 3:** Update factory in `src/lerobot/robots/factory.py`

### Task 3: Implement Custom Data Augmentation

**Step 1:** Create custom processor
```python
from lerobot.processor.processor import Processor

class MyAugmentationProcessor(Processor):
    def __init__(self, config):
        super().__init__(config)

    def process(self, batch):
        # Apply augmentation
        batch["observation.image"] = self.augment(batch["observation.image"])
        return batch

    def reverse(self, batch, keys):
        # No reverse needed for augmentation
        return batch
```

**Step 2:** Add to pipeline in policy processor

### Task 4: Debug Training Issues

**Enable Verbose Logging:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

**Check Data Loading:**
```python
from lerobot.datasets import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht")
sample = dataset[0]
print(sample.keys())
print({k: v.shape for k, v in sample.items() if hasattr(v, 'shape')})
```

**Visualize Dataset:**
```bash
lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0
```

**Check Model Forward Pass:**
```python
policy = make_policy(cfg, dataset.meta, env_cfg)
batch = next(iter(dataloader))
output = policy(batch)
print(output.keys())
```

**Use Debugger:**
```python
import debugpy
debugpy.listen(5678)
debugpy.wait_for_client()
```

### Task 5: Convert Pretrained Model Format

**From Custom Format to LeRobot:**
```python
import torch
from lerobot.policies.act import ACTPolicy, ACTConfig

# Load your model
checkpoint = torch.load("my_model.pth")

# Create LeRobot policy
config = ACTConfig(
    input_shapes={"observation.state": (14,)},
    output_shapes={"action": (14,)},
)
policy = ACTPolicy(config)

# Map weights
state_dict = policy.state_dict()
for key in state_dict.keys():
    if key in checkpoint:
        state_dict[key] = checkpoint[key]

policy.load_state_dict(state_dict)

# Save in LeRobot format
policy.save_pretrained("./converted_model")
policy.push_to_hub("username/converted-model")
```

### Task 6: Profile Training Performance

**Use PyTorch Profiler:**
```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for batch in dataloader:
        output = policy(batch)
        loss = policy.compute_loss(batch)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

**Monitor GPU Usage:**
```bash
# In terminal
watch -n 1 nvidia-smi
```

---

## Important Conventions

### Naming Conventions

**Files:**
- `snake_case.py` for all Python files
- `configuration_<policy>.py` for config files
- `modeling_<policy>.py` for model files
- `processor_<policy>.py` for processor files

**Classes:**
- `PascalCase` for all classes
- `<Name>Config` for configuration classes
- `<Name>Policy` for policy classes
- `<Name>Processor` for processor classes

**Functions/Methods:**
- `snake_case` for all functions and methods
- `make_<component>()` for factory functions
- `compute_<something>()` for computation functions

**Constants:**
- `UPPER_SNAKE_CASE` for constants
- Defined in `lerobot/utils/constants.py`

**Variables:**
- `snake_case` for all variables
- `cfg` for configuration objects
- `ds` for dataset objects
- `env` for environment objects

### Code Style

**Imports:**
```python
# Standard library
import os
from pathlib import Path

# Third-party
import torch
import torch.nn as nn
import numpy as np

# HuggingFace
from datasets import Dataset
from transformers import PreTrainedConfig

# Local
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
```

**Type Hints:**
```python
from typing import Any

def make_policy(
    cfg: PreTrainedConfig,
    dataset_meta: LeRobotDatasetMetadata,
    env_cfg: EnvConfig | None = None,
) -> PreTrainedPolicy:
    """Create a policy from configuration."""
    pass
```

**Docstrings (Google Style):**
```python
def compute_stats(
    dataset: LeRobotDataset,
    batch_size: int = 32,
) -> dict[str, dict[str, torch.Tensor]]:
    """Compute statistics for dataset normalization.

    Args:
        dataset: The dataset to compute statistics for.
        batch_size: Batch size for computation.

    Returns:
        Dictionary mapping feature names to statistics (min, max, mean, std).

    Raises:
        ValueError: If dataset is empty.
    """
    pass
```

### Git Commit Messages

**Format:**
```
<type>(<scope>): <subject>

<body>

<footer>
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test changes
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Maintenance tasks
- `ci`: CI/CD changes

**Examples:**
```
feat(policies): add VQBeT policy implementation

Implements Vector Quantized Behavior Transformer policy following
the paper by Lee et al. Includes configuration, model, and processor.

Closes #123
```

```
fix(dataset): resolve video frame extraction bug

Fixed issue where video frames were extracted with wrong timestamps
when fps != 30. Now uses correct timestamp calculation.

Fixes #456
```

---

## Critical Things to Know

### 1. Video-Based Dataset Storage

**LeRobot stores images as MP4 videos, not individual files.**

This is different from most robotics libraries and provides:
- 10-50x storage reduction
- Faster sequential reads
- Slightly slower random access

**Implications:**
- Dataset loading requires `torchcodec` (preferred) or `av` backend
- First access may be slow (video decoding)
- Efficient for sequential episode playback

**Video backends:**
```python
# Prefer torchcodec (faster, more reliable)
dataset = LeRobotDataset(repo_id, video_backend="torchcodec")

# Fallback to PyAV
dataset = LeRobotDataset(repo_id, video_backend="pyav")
```

### 2. Episode Boundaries Matter

**Actions and observations have temporal dependencies.**

**Critical:** Never batch samples from different episodes together for policies with temporal dependencies (e.g., LSTM, Transformer).

**Use episode-aware sampler:**
```python
from lerobot.datasets import EpisodeAwareSampler

sampler = EpisodeAwareSampler(
    dataset,
    batch_size=32,
    shuffle=True,
)
dataloader = DataLoader(dataset, batch_sampler=sampler)
```

### 3. Delta Timestamps Are Zero-Based

**Delta timestamps are relative to the indexed frame.**

```python
# CORRECT: 0 means "current frame"
delta_timestamps = {"observation.image": [-1, -0.5, 0]}

# WRONG: Don't use 1 to mean "current frame"
delta_timestamps = {"observation.image": [0, 0.5, 1]}
```

### 4. Normalization Is Critical

**Always normalize states and actions.**

Dataset statistics are computed and saved in `meta/stats.safetensors`:
```python
from lerobot.datasets import compute_stats

stats = compute_stats(dataset)
dataset.meta.stats = stats
dataset.save_meta()
```

**Use appropriate normalization mode:**
- `MIN_MAX`: For bounded actions (joint positions)
- `MEAN_STD`: For unbounded actions (velocities)
- `IDENTITY`: For already normalized data

### 5. Device Management

**Policies expect data on correct device.**

```python
# BAD: Don't manually move data
batch = {k: v.to("cuda") for k, v in batch.items()}

# GOOD: Use DeviceProcessor in pipeline
preprocessor = Pipeline([
    ...,
    DeviceProcessor(config={"device": "cuda"}),
])
processed_batch = preprocessor.process(batch)
```

### 6. Action Chunks vs Single Actions

**Some policies predict action sequences (chunks).**

- **ACT, Diffusion:** Predict chunks of 100 actions
- **SAC, TDMPC:** Predict single action

**Check policy config:**
```python
if hasattr(policy.config, "chunk_size"):
    print(f"Policy predicts {policy.config.chunk_size} actions")
else:
    print("Policy predicts single action")
```

### 7. Pre-commit Hooks Are Mandatory

**All PRs must pass pre-commit checks.**

```bash
# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

**Hooks include:**
- Ruff linting and formatting
- Trailing whitespace removal
- End-of-file fixer
- YAML/JSON validation

### 8. Test Artifacts Are in Git LFS

**Large test files use Git LFS.**

```bash
# Install git-lfs
brew install git-lfs  # macOS
sudo apt-get install git-lfs  # Ubuntu

# Initialize
git lfs install

# Pull artifacts
git lfs pull
```

### 9. Configuration Override Syntax

**Draccus uses dot notation for nested configs.**

```bash
# CORRECT
lerobot-train policy.type=act policy.chunk_size=100

# WRONG (YAML-style)
lerobot-train policy: {type: act, chunk_size: 100}
```

### 10. WandB Logging Setup

**WandB is opt-in via configuration.**

```bash
# Enable WandB
lerobot-train wandb.enable=true wandb.project=my_project

# Disable WandB
lerobot-train wandb.enable=false
```

**Login required:**
```bash
wandb login
```

---

## File Reference

### Most Important Files

**Core Library:**
- `src/lerobot/__init__.py` - Package initialization, registries
- `src/lerobot/datasets/lerobot_dataset.py` - Main dataset class (2000+ lines)
- `src/lerobot/policies/pretrained.py` - Base policy class
- `src/lerobot/processor/pipeline.py` - Processor pipeline (70K+ lines!)
- `src/lerobot/configs/train.py` - Training configuration

**Scripts:**
- `src/lerobot/scripts/lerobot_train.py` - Training entry point
- `src/lerobot/scripts/lerobot_eval.py` - Evaluation entry point
- `src/lerobot/scripts/lerobot_record.py` - Recording demonstrations

**Utilities:**
- `src/lerobot/utils/constants.py` - Global constants
- `src/lerobot/utils/hub.py` - HuggingFace Hub utilities
- `src/lerobot/datasets/compute_stats.py` - Statistics computation

**Tests:**
- `tests/conftest.py` - Pytest configuration
- `tests/fixtures/` - Shared test fixtures

**Documentation:**
- `README.md` - Main documentation
- `CONTRIBUTING.md` - Contribution guidelines
- `docs/source/` - Sphinx documentation

### Configuration Files

- `pyproject.toml` - Project metadata, dependencies, tool configs
- `.pre-commit-config.yaml` - Pre-commit hook configuration
- `.github/workflows/` - CI/CD workflows

### Policy Examples

**Good references for implementing new policies:**
- `src/lerobot/policies/act/` - Well-documented, full implementation
- `src/lerobot/policies/diffusion/` - Complex architecture example
- `src/lerobot/policies/sac/` - RL policy example
- `src/lerobot/policies/vqbet/` - VQ-VAE integration example

---

## Quick Reference Commands

### Installation
```bash
# Clone repository
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# Install with Poetry
conda create -y -n lerobot python=3.10 && conda activate lerobot
conda install ffmpeg -c conda-forge
poetry sync --all-extras
pre-commit install

# Or install with uv
uv venv --python 3.10 && source .venv/bin/activate
uv sync --all-extras
pre-commit install
```

### Training
```bash
# Train from scratch
lerobot-train policy.type=act dataset.repo_id=lerobot/pusht

# Resume from checkpoint
lerobot-train --resume=outputs/train/.../checkpoints/last

# Load config from hub
lerobot-train --config_path=lerobot/diffusion_pusht
```

### Evaluation
```bash
# Evaluate pretrained model
lerobot-eval --policy.path=lerobot/act_aloha_coffee --env.name=aloha

# Evaluate checkpoint
lerobot-eval --policy.path=outputs/.../pretrained_model --env.name=pusht
```

### Dataset Operations
```bash
# Visualize dataset
lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0

# Record demonstrations
lerobot-record --robot-type koch --repo-id username/my_dataset

# Edit dataset
lerobot-edit-dataset --repo-id lerobot/pusht --local-dir ./data
```

### Testing
```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/policies/test_act.py -sv

# With coverage
pytest tests/ --cov=lerobot --cov-report=html
```

### Code Quality
```bash
# Lint and format
ruff check .
ruff format .

# Run pre-commit
pre-commit run --all-files

# Type check
mypy src/lerobot/configs/
```

---

## Getting Help

**Documentation:**
- Main docs: https://huggingface.co/docs/lerobot
- API reference: https://huggingface.co/docs/lerobot/api
- GitHub: https://github.com/huggingface/lerobot

**Community:**
- Discord: https://discord.gg/s3KuuzsPFb
- GitHub Issues: https://github.com/huggingface/lerobot/issues
- HuggingFace Hub: https://huggingface.co/lerobot

**Contact:**
- Maintainer: Remi Cadene (remi.cadene@huggingface.co)
- Project Board: https://github.com/orgs/huggingface/projects/46

---

**End of CLAUDE.md**

This guide should help AI assistants navigate the LeRobot codebase efficiently. For the most up-to-date information, always refer to the official documentation and source code.

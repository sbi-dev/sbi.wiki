# Google Summer of Code with SBI

## Introduction

[`sbi`](https://sbi-dev.github.io/sbi/latest/) is participating in the [Google Summer of Code (GSoC)](https://summerofcode.withgoogle.com/) under the [NumFOCUS GSoC application](https://github.com/numfocus/gsoc/blob/master/README.md). It is a good project to
contribute to if you are interested in applying machine learning to solve real-world
scientific problems, working with experts in the field. 

`sbi` is an open source library for simulation-based inference (SBI). Many researchers use computer simulations to
understand complex systems, in fields like neuroscience, astrophysics, and epidemiology.
Often, these simulations are so complex that it's difficult or impossible to use
traditional Bayesian inference methods.  `sbi` offers a way to perform Bayesian
inference *without* needing a likelihood function, by using the simulator itself. It
uses modern probabilistic machine learning methods, like normalizing flows and neural
posterior estimation, to make this possible.  `sbi` is built on PyTorch and is designed
to be useful for both research and practical applications. 

## How to apply

If you're interested in contributing to `sbi` through Google Summer of Code, a good first
step is to get familiar with our project. We recommend starting by reading our
[contributing guide](https://sbi.readthedocs.io/en/latest/contributing.html), in particular our [note on AI coding tools](https://sbi.readthedocs.io/en/latest/contributing.html#using-ai-coding-assistants). Since `sbi` is built
on PyTorch, having a basic understanding of PyTorch will be very helpful (see more prerequisites below). We also recommend exploring our [tutorials](https://sbi.readthedocs.io/en/latest/advanced_tutorials.html) in the `sbi` documentation – they show how to use the package in practice.

A key part of the GSoC _application process_ for SBI is making a contribution to the `sbi`
codebase. This doesn't have to be a major feature; a small documentation improvement or
a fix for a minor bug is perfectly fine.  You can find some good starting points by
looking at our [beginner-friendly issues](https://github.com/sbi-dev/sbi/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22). This contribution (your pull request) shows us that you can work with the code and are serious about contributing.

**Useful Links:**

- [Documentation](https://sbi.readthedocs.io/)
- [GitHub Repository](https://github.com/sbi-dev/sbi)
- [Contribution Guide](https://sbi.readthedocs.io/en/latest/contributing.html)
- [Paper: "sbi reloaded" (JOSS 2025)](https://joss.theoj.org/)
- [Paper: SBI: A Practical Guide](https://arxiv.org/abs/2508.12939)

## Prerequisites

All projects require:

- Python proficiency
- Familiarity with PyTorch
- Experience with NumPy/SciPy scientific computing stack
- Ability to write tests with pytest
- Familiarity with git and GitHub workflow

Project-specific skills are listed below.

For any questions, or to discuss project ideas, please reach out to us via Discord ([get access here](https://github.com/sbi-dev/sbi/discussions/1318)). We're happy to help!

## Projects ideas

We've listed some project ideas below to get you started, but we're also open to your
own suggestions related to SBI! If you have an idea that's not on the list, please get
in touch with us on Discord *before* submitting a proposal. We won't consider proposals on unlisted topics from applicants who haven't discussed their idea with us first.

The ideas below are intentionally broad. Some might be too large for a single GSoC
project.  Your proposal should focus on a specific, manageable set of tasks that you can
realistically complete within the GSoC timeframe. We have added estimates for the complexity and duration for each project, but of course this also depends on your background. Please feel free to reach out to us to discuss your application or any questions!

### 1. Integrate Azula Library for Diffusion Sampling

#### Description

sbi implements score-based diffusion methods (FMPE, NPSE) for posterior estimation. Currently, sbi handles both training and sampling internally. The [azula](https://github.com/probabilists/azula) library provides state-of-the-art diffusion samplers (Heun, DDIM, DDPM, Adams-Bashforth) with Karras preconditioning and flexible noise schedules.

This project will integrate azula as an optional sampling backend while preserving sbi's training-side optimizations. A first suggestion for a potential design of this feature has been discussed in [#1468](https://github.com/sbi-dev/sbi/issues/1468), the design choices can be adapted during the initial planning or proposal phase. 

#### Expected Outcomes

1. **`SBIDenoiser` adapter**: Bridge class connecting sbi's score estimator interface to azula's denoiser protocol
2. **`AzulaDiffuser` wrapper**: User-facing class exposing azula samplers (Heun, DDIM, etc.) with sbi-compatible API
3. **Shape broadcasting utilities**: Handle dimension conventions between libraries (azula: `[B]`, sbi: `[B, 1, ...]`)
4. **Comprehensive benchmarks**: Compare azula samplers against sbi's current ODE solver on standard tasks (two-moons, SLCP, Gaussian mixture)
5. **Documentation and examples**: Tutorial showing how to use azula samplers with FMPE/NPSE

#### Required Skills

- PyTorch and neural network basics
- Prior exposure to generative models (VAEs, normalizing flows, or diffusion models) is beneficial
- Understanding of score-based generative models (can be deepened during community bonding)
- Familiarity with ODE solvers is helpful but not required

#### Resources

- [Azula documentation](https://azula.readthedocs.io/)
- sbi's `VectorFieldPosterior` and `ConditionalVectorFieldEstimator` classes
- Related issue: [#1468](https://github.com/sbi-dev/sbi/issues/1468)
- Related PR: [#1736 - explicit noise schedules](https://github.com/sbi-dev/sbi/pull/1736)

| **Size** | **Difficulty** | **Mentors** |
|----------|----------------|-------------|
| Medium (~175 hours) | Medium | Nicholas Junge, Jan Teusen |


### 2. Neural Network Builder API Refactor

#### Description

sbi's neural network factory functions (`posterior_nn`, `likelihood_nn`, `classifier_nn`) have grown organically and now have several usability issues:

| Problem | Current Behavior |
|---------|------------------|
| **Late validation** | Invalid model + kwargs fail only at build time, not when configured |
| **Mixed concerns** | Z-scoring statistics computed inside model construction |
| **Opaque configuration** | Builder callables cannot be inspected or serialized |

This project will refactor the neural network builder infrastructure to provide a cleaner internal API, improved user experience, and clear separation of concerns. The goal is fail-fast validation, inspectable configuration, and a layered API from high-level convenience to low-level flexibility. Implementation may follow a more functional approach (stateless functions, immutable configs) or retain sbi's object-oriented patterns—both are valid as long as the core issues are addressed.

#### API Design Example (OOP approach)

The refactored API would provide three levels of control:

```python
# High-level: String-based (quick experimentation, deprecated but supported)
trainer = NPE(prior, density_estimator="maf")

# Mid-level: Builder objects (recommended for production)
trainer = NPE(
    prior,
    density_estimator=DensityEstimatorBuilder(
        model="nsf",
        hidden_features=64,
        num_transforms=8,
    ),
    z_score=ZScoreConfig(theta="independent", x="structured"),
)

# Low-level: Custom module (full control)
trainer = NPE(prior, density_estimator=MyCustomFlow())
```

The `DensityEstimatorBuilder` validates configuration at construction time (fail-fast), can be inspected (`builder.get_config()`), and clearly separates z-scoring from model building.

#### Expected Outcomes

1. **Fail-fast validation**: Invalid configurations caught at construction time, not during training
2. **Typed, inspectable configuration**: Replace opaque builder callables with configuration objects that can be inspected, serialized, and validated
3. **Separation of concerns**: Decouple z-score computation from model construction
4. **Layered API**: High-level convenience (string-based) → mid-level (config objects) → low-level (custom builders)
5. **Trainer integration**: Update NPE, NLE, NRE, FMPE trainers with backward compatibility for existing code
6. **Migration path**: Deprecation warnings for legacy API, clear migration guide in documentation
7. **Comprehensive tests**: Cover validation, configuration serialization, and backward compatibility

#### Required Skills

- Strong Python fundamentals (dataclasses, type hints, Protocols)
- Familiarity with PyTorch `nn.Module` composition
- Experience with API design and backward compatibility
- Prior contributions to sbi or deep familiarity with the codebase strongly preferred

#### Resources

- [Zuko flows library](https://zuko.readthedocs.io/)
- sbi's `neural_nets/factory.py` and `neural_nets/estimators/` modules

| **Size** | **Difficulty** | **Mentors** |
|----------|----------------|-------------|
| Large (~350 hours) | Hard | Jan Teusen, Nicholas Junge |

---

### 3. Potential Function API Redesign

#### Description

sbi's potential function API (used for MCMC, variational inference, and rejection sampling) currently mixes stateful and stateless concerns. Classes bind observation data (`x_o`) implicitly via mutable state (`set_x()`), have inconsistent IID handling across subclasses, and exhibit unpredictable behavior during device transitions. This creates hidden dependencies and makes the code harder to maintain and extend.

This project will redesign the potential function API to eliminate mutable state, provide explicit callable contracts, and offer a cleaner user experience. The implementation may use a functional approach (stateless functions with explicit binding) or stateless OOP (classes without mutable state)—both are valid within sbi's design philosophy. The key goals are removing hidden dependencies, consistent IID handling, and a layered API from convenience functions to low-level customization.

#### Expected Outcomes

1. **Explicit callable contracts**: Uniform `(theta, x)` signature across all potential types, no hidden state injection
2. **Observation binding**: Clean mechanism to create sampler-compatible `theta -> log_prob` callables from potentials
3. **Layered API**: High-level convenience (one-liner factories) → mid-level (explicit binding) → low-level (custom potentials with Protocol for type safety)
4. **Consistent IID handling**: Each potential type explicitly documents and handles IID observations appropriately
5. **Improved device handling**: Eliminate state-resetting bugs in `.to()` methods, clear error messages for device mismatches
6. **Simplified VectorFieldPotential**: Reduce complexity through better composition without fragmenting into many classes
7. **Migration path**: Phased deprecation of `set_x()` with clear warnings and migration guide
8. **Comprehensive test suite**: Cover statelessness, IID handling per algorithm, custom potential validation, device consistency

#### Required Skills

- Strong Python fundamentals (Protocols, type hints, composition patterns)
- Familiarity with MCMC and gradient-based sampling concepts
- Experience with PyTorch autograd
- Experience with Bayesian inference workflows (e.g., using PyMC, NumPyro, or sbi)
- Familiarity with sbi's sampling infrastructure is a plus

#### Resources

- sbi's `inference/potentials/` module

| **Size** | **Difficulty** | **Mentors** |
|----------|----------------|-------------|
| Medium (~175 hours) | Medium| TBC |

---

### 4. DataLoader Support for Large-Scale Training

**Status (December 2026):** this project was not part of GSoC 2026. The maintainers implement it themselves, and the design has changed since this description: users will pass no z-score settings, and sbi will not ship an HDF5 dataset class. See [discussion #2220](https://github.com/sbi-dev/sbi/discussions/2220).

#### Description

Currently, `append_simulations(theta, x)` requires loading all simulation data into memory as tensors. This doesn't scale for large datasets where simulations are stored on disk (HDF5, zarr, etc.), the dataset exceeds available RAM or GPU VRAM, or users want to leverage distributed GPU training.

This project will add support for PyTorch Dataset objects, enabling out-of-core training with datasets of arbitrary size. The implementation includes streaming z-score computation using Welford's algorithm (O(1) memory), a refactored internal storage system using modern Python dataclasses, and comprehensive support for distributed training workflows.

#### Goal API Design Example

```python
import h5py
from torch.utils.data import Dataset
from sbi.inference import NPE

# Custom dataset for data on disk
class HDF5Dataset(Dataset):
    def __init__(self, path: str):
        self.file = h5py.File(path, 'r')
        self.theta = self.file['theta']
        self.x = self.file['x']

    def __len__(self):
        return len(self.theta)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.theta[idx], dtype=torch.float32),
            torch.tensor(self.x[idx], dtype=torch.float32),
        )

# Load dataset (data stays on disk, not in memory)
dataset = HDF5Dataset("large_simulations.h5")  # 10M samples, 50GB

# Create trainer and append dataset
trainer = NPE(prior=prior)
trainer.append_dataset(
    dataset,
    z_score_theta="independent",  # Required: explicit choice
    z_score_x="none",  # e.g., for image data
)

# Train-z-score stats computed internally via streaming algorithm
trainer.train(training_batch_size=1024)
posterior = trainer.build_posterior()
```

#### Expected Outcomes

1. **`append_dataset` method**: Accept PyTorch Dataset instead of tensors, with required z-score configuration
2. **Streaming z-score computation**: Welford's algorithm for memory-efficient statistics computation
3. **`SimulationStore` refactor**: Replace fragile parallel lists with type-safe dataclasses
4. **Multi-round SNPE support**: Correct proposal handling for sequential training with datasets
5. **Distributed training support**: Compatible with `DistributedSampler` and multi-GPU workflows
6. **Comprehensive testing**: Validate with real large datasets and distributed training scenarios
7. **Documentation**: How-to guide for "Training with Large Datasets" covering HDF5, zarr, and distributed setups

#### Required Skills

- PyTorch DataLoader/Dataset ecosystem
- Experience with large-scale data handling (HDF5, zarr, or similar)
- Understanding of distributed training concepts (helpful but can be learned)
- Familiarity with streaming algorithms (Welford's algorithm can be learned)
- Strong Python fundamentals (dataclasses, type hints)

#### Resources

- [PyTorch DataLoader documentation](https://pytorch.org/docs/stable/data.html)
- [Welford's online algorithm](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm)
- sbi's `inference/trainers/base.py` and `get_dataloaders` method
- Related PR discussion: [#1738](https://github.com/sbi-dev/sbi/pull/1738)

| **Size** | **Difficulty** | **Mentors** |
|----------|----------------|-------------|
| Medium (~175 hours) | Medium | TBC |

---

## Proposing Your Own Idea

We welcome project proposals beyond the ideas listed above! If you have an idea that would benefit sbi, please:

1. Open a [GitHub Discussion](https://github.com/sbi-dev/sbi/discussions) describing your idea
2. Explain the problem it solves and the expected impact
3. Discuss scope and feasibility with mentors before submitting your proposal

Good candidates for self-proposed projects:

- New inference methods from recent research papers
- Improved diagnostics or visualization tools
- Performance optimizations
- Integration with other scientific Python libraries

---

## Application Guidelines

Your proposal should include:

1. **Project understanding**: Demonstrate you understand the problem and sbi's current implementation
2. **Detailed plan**: Break the project into phases with clear milestones aligned to GSoC evaluations
3. **Timeline**: Weekly goals (without time estimates per task, but with clear ordering)
4. **Your background**: Relevant experience, coursework, or projects
5. **Community engagement**: Reference any issues, PRs, or discussions you've participated in
6. **Availability**: Confirm you can commit the required hours and note any planned absences

**Important**: Contact mentors early to discuss your proposal and get feedback before the deadline.

---

## Mentors

- **Jan Teusen (Boelts)** – AppliedAI Institute for Europe, GSoC Org Admin, `sbi` maintainer
- **Nicholas Junge** – AppliedAI Institute for Europe, GSoC Mentor
- more mentors to be confirmed.

Contact us via [GitHub Discussions](https://github.com/sbi-dev/sbi/discussions) or via Discord.
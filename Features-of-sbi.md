# Scope
This page lists some high-level features of sbi.
# Features as of v0.13.1
[PLAN] marks unimplemented features in the roadmap (ideally link to issues / PRs).
## Input handling
* `sbi` allows for numpy array-type inputs and autoconverts to pytorch tensors for internal processing
* [PLAN] `sbi` automatically moves inputs to the GPU by batches, when instructed to compute there
* ...
## Simulator handling 
* auto-parallelization / batching
* saving simulations triggered during training (currently this requires to access the attributes `x_roundwise` and `theta_roundwise`).
* can use data simulated offline [currently called `presimulated_data`]
## Inference methods
* Neural-based SBI targeting the missing likelihood, a likelihood ratio, or the posterior directly.
* Sequential versions that use the inference output to start a new round from a focused proposal, instead of an uninformed prior (SNPE, SNRE, SNLE).
* Leakage correction via ...
## Flexible density estimators
* state-of-the-art normalising flows thanks to `nflows`
* mixture-density networks (currently, only Gaussian mixture components are supported)
* a library of preconfigured sophisticated architectures for density estimation is bundled
* the user can plug arbitrary PyTorch modules
## Input processing and summary statistics
* the user can provide arbitrary trainable embedding networks
* optional input standardization
## Checkpointing during inference
* Run multiple rounds with checkpointing at round boundary.
* Ckeckpoint at arbitrary points during a round. Load from memory or from disk.
* [PLAN] checkpoints of anything should be reusable in future versions
## Error reporting and logging
* ...
## Sampling
* Sample using rejection sampling from posterior obtained with SNPE
* MCMC sampling for SNPE (in case of high leakage), SNLE, SNRE. Slice sampling with numpy is vectorized for speed. Other samplers are based on pyro (slice, HMC, NUTS).
* Sampling from posterior that has been conditioned on a subset of parameters.

## Analysis of resulting posteriors
* Plot samples in a 2D grid showing marginals and pairwise marginals of the parameters (`pairplot`)
* Plot densities in a 2D grid showing conditionals and pairwise conditionals of two parameters on all the others (`conditional_pairplot`).
** Some utilities to analyse such conditionals (e.g. correlation coefficients).

## Software qualities
* extensive testing coverage; coverage reports
* fully typed function signatures
* extensive API documentation, compiled at mackelab.org/sbi
* [PLAN] design rationales for major architecture choices and features
* available on pip (`pip install sbi`), [PLAN] conda.
* 

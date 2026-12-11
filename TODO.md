# To do

## Revisit profile REML

- Evaluate restoring the specialized profile solver for one single-effect variance
  block plus residual. It supported direct-only and social-only models, including an
  exact zero variance, but not a correlated direct-plus-social block.
- Separately consider a general profiled REML solver that profiles out an overall
  scale and optimizes the remaining variance and covariance parameters. Compare its
  numerical behavior, runtime, memory use, and boundary handling with AI-REML before
  deciding whether it is worth maintaining.

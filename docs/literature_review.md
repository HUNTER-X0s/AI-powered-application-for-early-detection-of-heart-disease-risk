# Literature Review & Algorithm Research

## Logistic Regression (LR)

**Idea:** Linear decision boundary with sigmoid/softmax.

**Strengths:** Fast, stable, interpretable coefficients/odds ratios;
calibrated probabilities; handles high-dimensional sparse features well.

**Weaknesses:** Linear by default; needs feature scaling; sensitive to
multicollinearity; underfits non-linear patterns unless you add
interactions/polynomials.

**When good for heart disease:** Strong as a baseline and for screening;
easy to explain to clinicians.

------------------------------------------------------------------------

## Support Vector Machine (SVM)

**Idea:** Maximizes margin; kernels add non-linearity.

**Strengths:** Excellent on medium/small datasets; robust to outliers
(with margin); kernels capture complex relations.

**Weaknesses:** Sensitive to C/γ choices; slower on large N; poor native
probability calibration (needs Platt scaling).

**When good:** If dataset is not huge and relationships are non-linear;
when you can afford tuning.

------------------------------------------------------------------------

## Random Forest (RF)

**Idea:** Ensemble of decision trees with bagging + feature subsampling.

**Strengths:** Handles mixed types, non-linearities, interactions;
tolerant to outliers; limited preprocessing; built-in feature
importance; handles some missingness.

**Weaknesses:** Less "white-box" than LR; can be memory-heavy; may
overfit small noisy datasets without tuning.

**When good:** Strong general-purpose choice for tabular medical data;
often a tough baseline to beat.

------------------------------------------------------------------------

## Feed-forward Neural Network (NN)

**Idea:** Stacked linear layers + non-linear activations.

**Strengths:** Highly flexible; can model complex interactions
automatically.

**Weaknesses:** Needs more data; careful regularization; more tuning;
lower out-of-the-box interpretability.

**When good:** Larger datasets or when you can incorporate richer
features (e.g., derived interactions) and can invest in tuning +
explainability tooling.

# Exploration notes

## OCR noise profile
Synthetic notes intentionally introduce character substitutions (`o`/`0`, `i`/`1`), doubled spaces, and truncated tokens to approximate legacy scanner output.

## Imputation hypothesis
Missing demographics are not MCAR: acuity and department correlate with age and length of stay. Iterative imputation conditioned on available covariates recovers a large share of corrupted rows (~40% salvage target on the demo set).

## Privacy posture
All processing is local (spaCy `en_core_web_sm` or blank English fallback). No note text leaves the machine.

# Training-only augmentation screening decision

These are **three-model temporary ensemble** results on the original shared
training split. They are not evaluation results or assignment scores and must
not be compared with the seven-CNN headline.

Temporary fitting-partition accuracy / unseen validation accuracy / matched
generalization gap:

- A, flip: **98.35% / 60.58% / 37.77 percentage points**.
- B, gentle color: **97.44% / 64.23% / 33.20 points**.
- C, rotation: **95.05% / 68.61% / 26.44 points**.
- D, translation: **92.49% / 62.77% / 29.72 points**.
- E, crop 0.85–1.0: **93.77% / 63.50% / 30.27 points**.

All four augmentations reduced the matched gap and improved held-out accuracy
on this split. Rotation improved validation accuracy by **8.03 points** and
reduced the gap by **11.33 points**. Gentle color improved validation by
**3.65 points**, reducing the gap by **4.57 points**. These two were promoted
using the predeclared top-two held-out accuracy rule.

Translation and crop also improved validation, but ranked below those two.
They were not rejected as universally ineffective, nor tested with seven
members in this cost-controlled experiment.

Fitting and validation accuracy use the *same temporary models*, fitting-only
normalization and deterministic full-image + flip inference. Training transforms
are off for both measurements. This is not a comparison of full-data training
accuracy with a different temporary model's validation accuracy.

Selection was saved to `augmentation_screen_selection.json` before any
evaluation predictions were read. Both promotion and threshold selection use
the same small validation split, so optimism is possible; improved held-out
accuracy is not proof of improved evaluation score or unseen-TA robustness.

The full evaluation and promoted seven-model results are recorded separately
in `augmentation_screen.json` / `.csv` and summarized in `augmentation_summary.md`.

# Domain score ensemble + object-aware τ

domain winner: `hgb[cnn+color+hog+lbp]`  learned τ=0.9801

| rank | strategy | detail | eval in | eval out | score | gate_in | gate_out |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | ens_zmean+fpr0.10 | holdout_q | 0.667 | 0.286 | **0.593** | 0.069 | 0.458 |
| 2 | ens_zmean+domain_auto | budget=0.05 | 0.688 | 0.339 | **0.592** | 0.032 | 0.358 |
| 3 | ens_zmean+obj_auto | budget=0.05 | 0.688 | 0.339 | **0.592** | 0.032 | 0.358 |
| 4 | ens_zmean+fpr0.05 | holdout_q | 0.688 | 0.339 | **0.592** | 0.032 | 0.358 |
| 5 | hybrid+fpr0.10 | holdout_q | 0.664 | 0.288 | **0.589** | 0.073 | 0.458 |
| 6 | hybrid_T0.75+fpr0.10 | holdout_q | 0.664 | 0.288 | **0.589** | 0.073 | 0.458 |
| 7 | hybrid_T1.25+fpr0.10 | holdout_q | 0.664 | 0.288 | **0.589** | 0.073 | 0.458 |
| 8 | hybrid_T1.5+fpr0.10 | holdout_q | 0.664 | 0.288 | **0.589** | 0.073 | 0.458 |
| 9 | hybrid_T2.0+fpr0.10 | holdout_q | 0.664 | 0.288 | **0.589** | 0.073 | 0.458 |
| 10 | hybrid_T0.5+fpr0.10 | holdout_q | 0.663 | 0.288 | **0.588** | 0.074 | 0.458 |
| 11 | hybrid_T0.5+domain_auto | budget=0.05 | 0.685 | 0.345 | **0.587** | 0.041 | 0.367 |
| 12 | hybrid_T0.5+obj_auto | budget=0.05 | 0.685 | 0.345 | **0.587** | 0.041 | 0.367 |
| 13 | hybrid_T0.5+fpr0.05 | holdout_q | 0.685 | 0.345 | **0.587** | 0.041 | 0.367 |
| 14 | hybrid_learned_tau | tau=0.9801 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 15 | hybrid+domain_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 16 | hybrid+obj_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 17 | hybrid+fpr0.05 | holdout_q | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 18 | hybrid_T1.25+domain_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 19 | hybrid_T1.25+obj_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 20 | hybrid_T1.25+fpr0.05 | holdout_q | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 21 | hybrid_T1.5+domain_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 22 | hybrid_T1.5+obj_auto | budget=0.05 | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 23 | hybrid_T1.5+fpr0.05 | holdout_q | 0.685 | 0.347 | **0.586** | 0.038 | 0.364 |
| 24 | hybrid_T0.75+domain_auto | budget=0.05 | 0.683 | 0.347 | **0.585** | 0.039 | 0.364 |
| 25 | hybrid_T0.75+obj_auto | budget=0.05 | 0.683 | 0.347 | **0.585** | 0.039 | 0.364 |

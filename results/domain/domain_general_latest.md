# Domain general improvement sweep

- UTC: `20261205_214721`
- Objective: maximize eval utility = TPR - 2.5*FPR (domain-only)
- No handout-specific color rules; CNN + score/ensemble/resize only

| size | mode | score | ens | acc | FPR | FNR | sep | util | budget |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | pad | proba | 3 | 0.678 | 0.041 | 0.686 | 0.324 | 0.212 | 0.05 |
| 64 | pad | proba | 1 | 0.672 | 0.031 | 0.714 | 0.327 | 0.209 | 0.05 |
| 64 | pad | proba | 1 | 0.672 | 0.031 | 0.714 | 0.327 | 0.209 | 0.05 |
| 64 | pad | logit_margin | 1 | 0.672 | 0.031 | 0.714 | 2.330 | 0.209 | 0.05 |
| 96 | pad | proba | 1 | 0.669 | 0.041 | 0.706 | 0.307 | 0.191 | 0.05 |
| 64 | squish | proba | 1 | 0.641 | 0.025 | 0.792 | 0.257 | 0.146 | 0.05 |
| 64 | crop | proba | 1 | 0.646 | 0.054 | 0.742 | 0.251 | 0.123 | 0.10 |
| 96 | squish | proba | 1 | 0.645 | 0.109 | 0.674 | 0.229 | 0.052 | 0.10 |
| 96 | crop | proba | 1 | 0.664 | 0.150 | 0.576 | 0.226 | 0.048 | 0.15 |
| 64 | pad | energy | 1 | 0.565 | 0.000 | 1.000 | 0.208 | 0.000 | 0.00 |
| 64 | pad | mahalanobis | 1 | 0.576 | 0.124 | 0.812 | 10.586 | -0.123 | 0.10 |

**Best:** size=64, mode=pad, score=proba, ensemble_n=3 → util=0.212, FPR=0.041, FNR=0.686, sep=0.324

CSV: `results/domain_general_20261205_214721.csv`

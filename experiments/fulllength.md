# Full-length paired comparison over all 35 test sequences

Baseline tier (`c=0.50`, `INSTANCE_SIZE=271`, `P=63.49`) re-measured in the same
environment as the two tiers, so every entry is a per-sequence difference rather
than a difference between runs of different provenance. Success is the AUC over
21 IoU thresholds. Scripts: `full_tiers.py` (measurement), `paired_two.py`
(statistics and tables, in the paper's repository).

| Tier | Geometry | Success | delta | 95% CI (t) | 95% CI (BCa) | W/L | p |
|---|---|---|---|---|---|---|---|
| plateau centre | 0.4480$\times$279 | 0.5981 | -0.0276 | [-0.0726, +0.0174] | [-0.0712, +0.0148] | 14/21 | 0.144 |
| cliff onset | 0.3183$\times$303 | 0.2171 | -0.4086 | [-0.4797, -0.3375] | [-0.4720, -0.3379] | 0/35 | 5.82e-11 |

Baseline 0.6257

| Seq | Frames | Base | d(plateau centre) | d(cliff onset) |
|---|---|---|---|---|
| ball | 624 | 0.6683 | -0.0033 | -0.5892 |
| basketball | 185 | 0.4404 | -0.0533 | -0.0311 |
| board | 470 | 0.7100 | -0.0107 | -0.5706 |
| book | 600 | 0.7739 | -0.0139 | -0.5310 |
| bus | 130 | 0.7498 | -0.0147 | -0.3220 |
| bus2 | 325 | 0.6812 | +0.1519 | -0.5411 |
| campus | 975 | 0.2724 | +0.1437 | -0.0533 |
| car | 100 | 0.7362 | +0.0195 | -0.4224 |
| car2 | 130 | 0.6832 | -0.2099 | -0.4703 |
| car3 | 330 | 0.5612 | +0.0056 | -0.0898 |
| card | 929 | 0.6503 | +0.0184 | -0.5562 |
| coin | 148 | 0.7416 | +0.0328 | -0.3382 |
| coke | 730 | 0.5585 | -0.1352 | -0.4556 |
| drive | 724 | 0.7730 | +0.0055 | -0.6956 |
| excavator | 500 | 0.5137 | +0.0246 | -0.4274 |
| face | 278 | 0.8034 | -0.0067 | -0.6850 |
| face2 | 1110 | 0.8143 | -0.1057 | -0.7059 |
| forest | 529 | 0.7168 | -0.0410 | -0.5323 |
| forest2 | 362 | 0.6123 | -0.0474 | -0.5130 |
| fruit | 551 | 0.5413 | +0.0247 | -0.4125 |
| hand | 183 | 0.6786 | -0.0206 | -0.5563 |
| kangaroo | 116 | 0.6909 | -0.0731 | -0.5456 |
| paper | 277 | 0.7593 | +0.0239 | -0.6572 |
| pedestrain | 305 | 0.5959 | +0.0155 | -0.0486 |
| pedestrian2 | 362 | 0.6843 | -0.0279 | -0.3840 |
| player | 900 | 0.7809 | -0.0239 | -0.6753 |
| playground | 799 | 0.3649 | +0.3813 | -0.2954 |
| rider1 | 335 | 0.4733 | -0.0971 | -0.0932 |
| rider2 | 209 | 0.7446 | -0.2632 | -0.3666 |
| rubik | 525 | 0.6883 | +0.0148 | -0.5170 |
| student | 395 | 0.3026 | +0.1103 | -0.0497 |
| toy1 | 375 | 0.3702 | -0.0428 | -0.2020 |
| toy2 | 600 | 0.4821 | -0.2792 | -0.4054 |
| trucker | 220 | 0.6351 | -0.0810 | -0.4323 |
| worker | 1208 | 0.6482 | -0.3881 | -0.1303 |

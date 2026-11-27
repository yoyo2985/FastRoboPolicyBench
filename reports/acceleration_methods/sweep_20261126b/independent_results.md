# Frozen independent paired evaluation

50 preregistered scenes per policy; five batch10 groups. Models/configurations were selected before testing. C2 New12 is a different feedback frequency. Bootstrap intervals are exploratory percentile estimates, not proof of equivalence.

|Method|C|Success/50|Mean score|Decision P95 ms|Model ms/control|Wall s|
|---|---:|---:|---:|---:|---:|---:|
|dp|8|27/50|0.8947|1029.94|15.651|199.61|
|fast20_c8|8|22/50|0.8110|212.77|3.239|53.11|
|flow10_c8|8|14/50|0.7750|112.15|1.576|34.75|
|new12|2|30/50|0.9116|1208.55|11.890|157.61|

Paired Flow differences:

- vs dp: wins/losses 4/17, success difference -26.0%, paired bootstrap95 [-42.0%, -10.0%].
- vs fast20_c8: wins/losses 8/16, success difference -16.0%, paired bootstrap95 [-34.0%, +2.0%].
- vs new12: wins/losses 5/21, success difference -32.0%, paired bootstrap95 [-50.0%, -14.0%].

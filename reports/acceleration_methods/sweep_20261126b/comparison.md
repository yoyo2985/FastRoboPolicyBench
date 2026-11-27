# Acceleration sweep: protocol-separated comparison

Scope: development seeds 13600000–13600009 and independently preregistered groups are separated below; batch10 is required for a directly matched comparison. C2 and C8 remain separate. CSV source paths and raw JSON preserve provenance. VERIFIED means actually evaluated, not that quality targets passed. Independent aggregates and paired uncertainty are in independent_results.md.

Decision percentiles include every statistics call, including startup. ms/control divides synchronized batch model time by actual actions across the batch; it is not single-environment latency. Wall time includes non-model work and is not separately measured simulator time. Training hours are manifest loop wall time /3600, not kernel-only time. Missing values are unknown, never zero.


## Observed development

|Run / method|Status|C|Batch|Success / episodes|Score|P95 ms|ms/control|Wall s|
|---|---|---|---|---|---|---|---|---|
|baselines/dp|VERIFIED|8|10|7/10|0.85538|1027.91148|17.5164|39.36674|
|baselines/fast20_c2|VERIFIED|2|10|3/10|0.98363|210.42134|11.47571|33.2492|
|baselines/fast20_c8|VERIFIED|8|10|4/10|0.90833|204.86857|3.25791|10.43617|
|baselines/mip3k|VERIFIED|8|10|1/10|0.64573|35.41102|1.27222|7.19273|
|baselines/new12|VERIFIED|2|10|5/10|0.92237|1208.82721|14.95471|34.73577|
|baselines/rti|VERIFIED|1|10|1/10|0.96601|35.83404|3.95418|14.39369|
|baselines/step4_3000|VERIFIED|2|10|4/10|0.81333|50.11604|3.16387|10.37423|
|flow_c8_nfe10|VERIFIED|8|10|5/10|0.95153|103.8123|1.7493|6.85137|
|flow_c8_nfe10_gaussian_dev|VERIFIED|8|10|3/10|0.97307|102.46583|1.57771|6.8794|
|flow_c8_nfe2|VERIFIED|8|10|2/10|0.78611|21.95382|0.44208|4.02447|
|mf_c8_nfe1|VERIFIED|8|10|0/10|0.20079|11.32383|0.27582|3.77192|
|mf_c8_nfe2|VERIFIED|8|10|1/10|0.58088|23.20879|0.40048|4.12209|
|mip_c8_nfe2|VERIFIED|8|10|4/10|0.73636|21.88155|0.54733|4.23775|
|psd_c8_nfe1|VERIFIED|8|10|0/10|0.53508|14.10428|0.33084|4.63635|
|psd_c8_nfe2|VERIFIED|8|10|1/10|0.7751|23.85568|0.40676|4.28559|

## Independent groups (aggregate separately)

|Run / method|Status|C|Batch|Success / episodes|Score|P95 ms|ms/control|Wall s|
|---|---|---|---|---|---|---|---|---|
|independent/dp/0|VERIFIED|8|10|7/10|0.99459|1022.50471|16.93307|40.42792|
|independent/dp/1|VERIFIED|8|10|4/10|0.76645|1049.71638|15.27846|40.4961|
|independent/dp/2|VERIFIED|8|10|6/10|0.98463|1000.14453|15.96121|39.50387|
|independent/dp/3|VERIFIED|8|10|3/10|0.72857|986.46314|12.91633|39.4923|
|independent/dp/4|VERIFIED|8|10|7/10|0.99928|1006.9849|18.09186|39.68569|
|independent/fast20_c8/0|VERIFIED|8|10|5/10|0.89327|223.76432|3.53318|10.7428|
|independent/fast20_c8/1|VERIFIED|8|10|5/10|0.69785|203.68868|3.01355|10.53712|
|independent/fast20_c8/2|VERIFIED|8|10|3/10|0.87949|215.76278|2.79966|11.02991|
|independent/fast20_c8/3|VERIFIED|8|10|3/10|0.6975|206.81443|3.15472|10.76345|
|independent/fast20_c8/4|VERIFIED|8|10|6/10|0.8869|206.73555|3.91381|10.04166|
|independent/flow10_c8/0|VERIFIED|8|10|4/10|0.90779|120.16341|1.65278|6.93635|
|independent/flow10_c8/1|VERIFIED|8|10|4/10|0.83061|115.51421|1.68361|6.92432|
|independent/flow10_c8/2|VERIFIED|8|10|3/10|0.66879|106.22997|1.5876|6.94331|
|independent/flow10_c8/3|VERIFIED|8|10|1/10|0.71385|99.51795|1.44629|7.00899|
|independent/flow10_c8/4|VERIFIED|8|10|2/10|0.75396|102.90604|1.52624|6.93303|
|independent/new12/0|VERIFIED|2|10|6/10|0.99288|969.46705|11.90596|28.28098|
|independent/new12/1|VERIFIED|2|10|4/10|0.82499|1221.05644|12.51629|35.35621|
|independent/new12/2|VERIFIED|2|10|8/10|0.94966|995.26761|11.13968|28.9908|
|independent/new12/3|VERIFIED|2|10|5/10|0.79958|1229.34173|12.80354|35.57841|
|independent/new12/4|VERIFIED|2|10|7/10|0.99113|1012.18202|10.98739|29.40002|

## Unavailable or historical-only

|Run / method|Status|C|Batch|Success / episodes|Score|P95 ms|ms/control|Wall s|
|---|---|---|---|---|---|---|---|---|
|ConsistencyPolicy|NOT_AVAILABLE||||||||
|OneDP|NOT_AVAILABLE||||||||
|3DFlowPolicy|NOT_AVAILABLE||||||||
|BC-RNN|HISTORICAL_ONLY||||||||
|ACT|HISTORICAL_ONLY||||||||
|StreamingDP|HISTORICAL_ONLY||||||||

Discovered 35 statistics runs, 350 episode records, 48 media entries.
No media/recording timings are pooled into statistics. An index without verified behavior parity is merely indexed, not asserted equivalent. Missing methods are not evaluated as random networks. Historical-only methods are not pooled with current sweep statistics. Actual training updates are read from manifests, never assumed to be 10000.

Protocol checks (review before drawing conclusions):
- baselines/dp: batch/range matched
- baselines/fast20_c2: batch/range matched
- baselines/fast20_c8: batch/range matched
- baselines/mip3k: batch/range matched
- baselines/new12: batch/range matched
- baselines/rti: batch/range matched
- baselines/step4_3000: batch/range matched
- flow_c8_nfe10: batch/range matched
- flow_c8_nfe10_gaussian_dev: batch/range matched
- flow_c8_nfe2: batch/range matched
- independent/dp/0: batch/range matched
- independent/dp/1: batch/range matched
- independent/dp/2: batch/range matched
- independent/dp/3: batch/range matched
- independent/dp/4: batch/range matched
- independent/fast20_c8/0: batch/range matched
- independent/fast20_c8/1: batch/range matched
- independent/fast20_c8/2: batch/range matched
- independent/fast20_c8/3: batch/range matched
- independent/fast20_c8/4: batch/range matched
- independent/flow10_c8/0: batch/range matched
- independent/flow10_c8/1: batch/range matched
- independent/flow10_c8/2: batch/range matched
- independent/flow10_c8/3: batch/range matched
- independent/flow10_c8/4: batch/range matched
- independent/new12/0: batch/range matched
- independent/new12/1: batch/range matched
- independent/new12/2: batch/range matched
- independent/new12/3: batch/range matched
- independent/new12/4: batch/range matched
- mf_c8_nfe1: batch/range matched
- mf_c8_nfe2: batch/range matched
- mip_c8_nfe2: batch/range matched
- psd_c8_nfe1: batch/range matched
- psd_c8_nfe2: batch/range matched

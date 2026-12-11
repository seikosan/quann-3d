# fraud/results — artifact manifest (provenance)

> Why this file: the `.pt` checkpoints were originally saved as `quann_{cfg}.pt`
> (no scale tag) so runs **clobbered** each other, while metrics went to
> `quann_{scale}.json`. The checkpoint and the JSON drifted apart and recorded
> AUCs stopped reproducing. See `../REVISION.md`.
>
> All times local. `quantizer=` means the input FeatureQuantizer (bin edges,
> category maps, offsets) is bundled in the checkpoint — required for a
> reproducible AUC and a complete deploy artifact. **Old 10-16 files predate
> the fix** and may carry `quantizer=no`.

## Canonical artifacts

| Artifact | Saved | Size | Model (D/d_cloud/points) | Recorded AUC-ROC | Test n | quantizer | Status |
|---|---|---|---|---|---|---|---|
| `quann_full_hybrid.pt` | 10-17 20:26 | 637KB | 8/128/**214** | 0.9351 stored / **0.9451** edge | 4.7M | yes | legacy 10-17 evaluation; corrected rerun below |
| `quann_hybrid_full.pt` | 10-17 20:26 | 637KB | 8/128/**214** | 0.9351 stored / **0.9451** edge | 4.7M | yes | legacy pinned alias record |
| `quann_hybrid.pt` | 10-17 20:26 | 637KB | 8/128/**214** | 0.9351 stored / **0.9451** edge | 4.7M | yes | legacy mutable-alias record |
| `quann_pure.pt` | 10-16 13:40 | 294KB | 8/64/214 | 0.4502 (stored) | 4.7M | no | historical pure 0th-order run (≈ random) |
| `quann_backprop.pt` | 10-16 11:59 | 227KB | 8/64/0 | 0.8938 (stored) | 4.7M | no | historical backprop ceiling |
| `quann_rich_d16.pt` | 10-17 11:31 | 3.0MB | 16/256/242 | 0.9770 | 4.7M | yes | rich-points D=16, K=20 |
| `quann_rich_d32.pt` | 10-17 13:41 | 3.2MB | 32/256/242 | **0.9792** | 4.7M | yes | rich-points D=32, K=20 |
| `quann_full.json` | 10-16 | 4KB | — | hybrid 0.9581 / pure 0.45 / bp 0.89 | 4.7M | — | historical full-run metrics |
| `quann_large.json` | 10-16 | 4KB | — | hybrid 0.9745 / bp 0.96 | 10K (5% fraud) | — | historical enriched-test metrics; checkpoint lost |
| `duels_quann.json` | 10-17 | 4KB | — | XGB 0.9938 / LGBM 0.9899 / FTT 0.9831 | 4.7M | — | matched baselines |
| `strong_reader.json` | 10-16 | 1KB | — | 64/64→0.969, 128/128→0.975, 256/256→0.975 | 4.7M | — | frozen D=8 points + strong readers |
| `rich_points.json` | 10-17 | 3.6KB | — | D=16 0.9770 / D=32 0.9792 | 4.7M | — | rich-points metrics |
| `edge_eval.json` | 10-17 20:32 | 1.8KB | 8/128/214 | FP32 0.9451 / INT8-channel 0.9367 | 4.7M | bundled | current edge footprint/latency/ONNX/INT8 |
| `edge_eval_full_scale.json` | 10-17 20:32 | 1.8KB | 8/128/214 | FP32 0.9451 / INT8-channel 0.9367 | 4.7M | bundled | full-scale edge snapshot |
| `full_scale_hybrid.json` | 10-17 20:26 | 1.5KB | 8/128/214 | balanced 100K 0.9351 | 100K | — | current full-scale training metrics |
| `edge_deploy.onnx` | 10-17 20:26 | 556KB | 8/128/214 | — | — | baked graph | current deploy graph |
| `explain_pilot.json` | 10-19 11:06 | 75KB | 8/128/214 | sample AUC-PR 0.2555 / ROC 0.8286 | 827 User0 sample | bundled | point-ablation explanation pilot |
| `explain_upper_slice.json` | 12-12 00:19 | 88KB | 8/128/**215** | full AUC-PR 0.3136 / ROC 0.9520 | 2,372,258 scored / 50K attributed | bundled | corrected full-test upper-slice explanation (`logs/run_fraud_reruns_20261212.log:32-34`) |
| `false_alarm_audit.json` | 12-12 00:16 | 47KB | 8/128/215 | audit-threshold metrics; see comparison below | 2,372,258 scored / 39,761 FP + 2,000 TN attributed | bundled | corrected operational-threshold false-alarm audit (`logs/run_fraud_reruns_20261212.log:19-22`) |
| `deploy/` (manifest+quantizer+decoder; `model.onnx` gitignored) | 10-19 20:20 | 3+5+16+543KB | 8/128/214 | — | 19.96K User0 self-test | bundled | current deploy package: ONNX + quantizer + token decoder |

## The 0.9745 vs 0.9581 question, resolved

* `quann_large` (210 pts, 0.9745) was measured on a **10K, 5%-fraud enriched
  test**; its checkpoint was clobbered and is lost.
* The historical `quann_full` 0.9581 reading came from a no-quantizer checkpoint
  and could not be reproduced bit-for-bit.
* The 10-17 evaluation of `quann_full_hybrid.pt` (`d_cloud=128`, 214 points)
  bundled its trained quantizer and recorded **0.9451** on the then-reported
  4.7M natural-rate test; INT8 channel-wise was **0.9367**. These are legacy
  measurements, not the corrected 2026-12-12 rerun below.

## 2026-12-12 rerun — before/after

The `_prefix_20261026.json` files remain unchanged as the legacy snapshot. Values below are copied from those files and the current raw JSONs; thresholds belong to each artifact's reported operating point and are not a fixed-threshold comparison. The audit rerun log records its threshold as validation-selected (`logs/run_fraud_reruns_20261212.log:18`).

| Measure | Before | After | Raw source (before → after) |
|---|---|---|---|
| Natural test / fraud rows | 4,700,000 / 6,110 | 2,372,258 / 3,150 | `explain_upper_slice_prefix_20261026.json:14-15` → `explain_upper_slice.json:14-15`; audit agrees `false_alarm_audit.json:6-8` |
| Full-test AUC-PR / AUC-ROC | 0.255978 / 0.945075 | 0.313588 / 0.951962 | `explain_upper_slice_prefix_20261026.json:30-31` → `explain_upper_slice.json:31-32` |
| Upper-slice fraud token examples | `Merchant City=Rome`; `MCC=5942` | `Merchant City=Rome`; rare merchant-name hashes; `Merchant State=ONLINE`; `MCC=5970` | `explain_upper_slice_prefix_20261026.json:652-656,1725-1730` → `explain_upper_slice.json:826-833,876-883,996-1002` |
| Stored threshold (upper-slice / audit) | 0.996944 / 0.996944 | 0.960519 / 0.599860 (unresolved mismatch) | `explain_upper_slice_prefix_20261026.json:29` + `false_alarm_audit_prefix_20261026.json:9` → `explain_upper_slice.json:30` + `false_alarm_audit.json:9` |
| Audit TP / FP / FN | 1,842 / 9,942 / 4,268 | 2,364 / 39,761 / 786 | `false_alarm_audit_prefix_20261026.json:11-16` → `false_alarm_audit.json:11-16` |
| Audit precision / recall | 0.156314 / 0.301473 | 0.056119 / 0.750476 | `false_alarm_audit_prefix_20261026.json:15-16` → `false_alarm_audit.json:15-16` |
| Leading FP slices | `MCC=5311` 0.6094; `amount>100` 0.7320; `Merchant State=ONLINE` 0.9434 | `Merchant State=ONLINE` 0.9311; `Merchant Name=other` 0.9889; `Use Chip=Online Transaction` 0.9183; `MCC=5311` 0.2206 | `false_alarm_audit_prefix_20261026.json:746-762,770-786` → `false_alarm_audit.json:906-913,918-925,930-937,954-961` |
| Dominant-pair joint masks | 3 dominant pairs, n=558/80/80; one-row joint set also present | 3 dominant pairs, n=36,697/13,666/13,204; `joint` is empty | `false_alarm_audit_prefix_20261026.json:894-923` → `false_alarm_audit.json:1048-1088` |

The current upper-slice metric record stores threshold 0.960519 (`explain_upper_slice.json:30`), while the audit stores 0.599860 (`false_alarm_audit.json:9`); both outputs describe the same corrected test population, but the threshold discrepancy is unresolved. Do not combine their threshold-dependent confusion counts. The new audit also overturns the old “score-saturated” characterization: its FP probability median is 0.860336, not approximately 0.999 (`false_alarm_audit.json:20-24`; old median `false_alarm_audit_prefix_20261026.json:20-24`). The new joint-mask unflag rates are 1.0000 / 0.9960 / 0.9983, exceeding their paired single-mask rates; the old additive interpretation does not carry over (`false_alarm_audit.json:1054-1087`).

Architecture imprint from the current raw artifact: input D=8; hidden d_cloud=128 and d_model=32; output P(fraud)=1; total parameter count is not recorded in these result JSONs; FS group 1 / FSG group 3 / budget B are not applicable to this fraud-classifier rerun (`explain_upper_slice.json:45-51`).

## Current explanation surface

`explain_pilot.json` reports decoded tokens, leave-one-point-out logit
contributions, class-stratified rankings, and human-readable cases.
`explain_upper_slice.json` covers the corrected 2,372,258-row natural test
with a 50,000-row enriched upper slice. `false_alarm_audit.json` reports the
39,761 false-positive population at its validation-selected audit threshold,
per-token slices, single-mask counterfactuals, and three dominant-pair masks.
See the before/after table above; audit and upper-slice thresholds differ, and
the cause is not established.

The same surface is packaged for deployment in `deploy/` (`export_deploy.py`):
the `edge_deploy.onnx` graph re-exported + the bundled `FeatureQuantizer`
(`quantizer.json`) + a full-vocabulary `token_decoder.json`, with a
`manifest.json` recording the source-checkpoint sha256, each artifact's
sha256/size, and a 19,963-row real-row torch↔ONNXRuntime parity of 1.5e-6.

## Sade Anlatım

Sahtekârlık işlemleri için düzeltilmiş testi yeniden ölçtük; beklentimiz yeni sonuçları aynı yerde
kaydedip yanlış işaretlenen işlemlerin hangi özelliklerle ilişkili olduğunu
göstermekti. Yeni testte 2,372,258 işlem vardı (`fraud/results/explain_upper_slice.json:14-15`). İki puan elde edildi: 0.3136, sahtekâr işlemleri öne alma becerisini; 0.9520 ise
sahtekâr ve normal işlemleri ayırma becerisini özetliyor (`fraud/results/explain_upper_slice.json:31-32`). Ayrı incelemede 39,761
normal işlem yanlışlıkla sahtekâr diye işaretlendi (`fraud/results/false_alarm_audit.json:13,18`). Tüm test puanlandı ama
ayrıntılı açıklamalar yalnız en yüksek riskli 50,000 işlemle sınırlı tutuldu
(`fraud/results/explain_upper_slice.json:5-11`); bu örneklem doğal dağılımı temsil etmiyor. Modeli yeniden tasarlamadık; eski
ve yeni ölçümleri yan yana koyup eski kayıtları koruduk, böylece hangi sonucun
hangi testten geldiği izlenebiliyor. İki yeni dosyanın karar sınırları farklı;
nedeni bilinmediği için sonuçlar birlikte yorumlanamıyor.
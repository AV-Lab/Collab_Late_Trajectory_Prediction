# OPV2V observation and forecast horizon configs

This bundle contains ten saved runtime configs: five predictor assignments, each at 10 observed / 20 forecast steps and 20 observed / 30 forecast steps. All use the OPV2V test split at 10 Hz, physical V1 as ego, and physical V2 as the sole sharing vehicle.

## Random selection

The candidates are the ten historical random assignments in `../test_v1_10_20/experiment.json` (source configs 02 through 11). The extra all-LSTM baseline is outside this candidate pool. Selection is without replacement using Python `random.Random(42).sample(range(10), 5)`. The draw is `[1, 0, 4, 9, 6]` using zero-based candidate indices; the saved pair order is the original candidate order `[0, 1, 4, 6, 9]`.

| Pair | V1 ego | V2 sharing | Source config |
|---|---|---|---|
| config_01 | GRIP++ | LSTM | config_02 |
| config_02 | GAN | GRIP++ | config_03 |
| config_03 | GRIP++ | GCN | config_06 |
| config_04 | GAT | Transformer | config_08 |
| config_05 | LSTM | GAT | config_11 |

The same five assignments apply in both settings and are the frozen selection to reuse for the later DeepAccident configs.

## Files

- `obs_10_pred_20/config_01.yaml` through `config_05.yaml`
- `obs_20_pred_30/config_01.yaml` through `config_05.yaml`
- Fitted certificates for the six selected predictor types: `OPV2V/certificates/{10_20,20_30}/model/clean/` under the physical dataset root recorded in `data/CERTIFICATES.txt` at the project root
- `experiment.json`: selection algorithm and seed, all candidates and selected pairs, scene list, fixed settings, config/checkpoint/certificate SHA256 identities, and reporting plan
- `validation.json`: parser, artifact identity, and comparison checks

Run configuration loading from the repository root. Dataset files, saved CenterPoint detections, and the corresponding checkpoints under `checkpoints/OPV2V/{10_20,20_30}/` are required locally. Their existing locations are preserved; model weights and dataset files are not duplicated in this config bundle. Fitted certificates are referenced directly in external dataset storage. Their embedded paths record historical fitting provenance; runtime YAML certificate references are absolute external paths, while checkpoint references remain repository-relative. Checkpoint/certificate validation still uses file hashes.

## Fixed runtime conditions

Both settings retain the same saved CenterPoint detections, 50 m detector range, distance-association tracker, 2.0 s tracking buffer, 0.1 s broadcast interval, listener without artificial drops, linear Category L fusion with at least 85% continuous coverage, and Category S GP fusion with at least 10 aligned points. Observation/prediction lengths and their corresponding checkpoint and certificate references are the intended differences. Resource settings remain physical GPU1, one CPU/thread, 3 GiB allocation limit, 3.5 GiB RSS stop, and a 0.25 Torch allocator fraction when execution is later prepared.

## Reporting and execution

The requested horizon table compares the paired ego-local metrics `ego_observed_before` and `ego_observed_after`, including unchanged ego fallback. Category S is retained in runtime but excluded from the horizon table errors. Percentage improvement is calculated from aggregate paired errors; a zero ego error is N/A. The common-origin key is scenario, GT object ID, and prediction timestamp. The choice between complete GT futures and available capped futures remains to be settled before evaluation; it does not change these runtime YAML files.

Run each saved YAML through the production `main.py` entry point. See the
project README for the direct launch command.

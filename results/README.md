# SecPFL experiment data

These files contain the reported numerical results and selected-checkpoint metrics for the journal experiments. Table numbers refer to the revised manuscript. The tables are UTF-8 CSVs. The raw records in `cpu_reference/` include [server checks](cpu_reference/cpu_server.json) and [training traces](cpu_reference/training_check.jsonl). See the [CPU guide](../cpu_reference/README.md) for the corresponding drivers and record formats. Empty cells mean that a quantity is inapplicable, unavailable or absent from the corresponding table. A measured zero is written as a number.

## Data files

| Source | File | Contents |
| --- | --- | --- |
| IV–VI | [performance.csv](performance.csv) | Six task scores, modeled payloads and client adaptation results for 17 main and 8 budget configurations |
| IV, VI, VIII, IX and §V-E | [seed_metrics.csv](seed_metrics.csv) | 115 table entries with seed, selected round, scores and available traffic metrics |
| §V-A | [support.csv](support.csv) | Eligible and available slots in each of 135 main SecPFL rounds |
| VII | [factor_error.csv](factor_error.csv) | Relative product discrepancy and compatibility with additive factor summation |
| VIII | [ablation.csv](ablation.csv) | Seven Llama configurations under the restrictive prior |
| IX | [semantic_heterogeneity.csv](semantic_heterogeneity.csv) | Three semantic partitions and two methods per partition |
| X(a) | [local_time.csv](local_time.csv) | Client processing time in seconds, including the residual training cost |
| X(b) | [client_latency.csv](client_latency.csv) | Predicted time and speedup at 10, 50 and 100 Mbps |
| XI | [cpu_aggregation.csv](cpu_aggregation.csv) | CPU time, traffic and eligible slots on synthetic adapter-shaped inputs |
| XII | [cpu_recovery.csv](cpu_recovery.csv) | All 40 recovery trials, including integer residuals and maximum decoded errors |
| XIII | [cpu_training.csv](cpu_training.csv) | Correct counts per seed and accuracy for six digits classification controls |

## Reading the training metrics

- The `table` column distinguishes main, tiered-budget, ablation, semantic heterogeneity and dropout experiments. In `performance.csv`, rows labeled IV also include the Table V client statistics where available. The five task columns other than CSQA are BoolQ, WinoGrande, ARC-Easy, ARC-Challenge and OBQA. `six_task` is the unweighted mean of all six multiple-choice accuracies. All methods train on CSQA and OBQA. The CSQA validation items also enter checkpoint selection, so results involving this split are development measures.
- Scores are percentages, variances are in squared percentage points and `_sd` denotes the sample standard deviation across seeds. For each configuration, aggregate the recorded per-seed score directly to avoid rounding the individual tasks twice. The centralized Mistral reference has only seed 42. The other main and budget configurations use 41, 42 and 43.
- `client_mean` and `client_min` summarize client answer-token accuracy after two local adaptation epochs. `client_variance` weights clients equally. The weighted variance uses local evaluation-set sizes. The weighted columns come from the reported tables. The seed export contains aggregate client metrics only.
- The 115 entries comprise 73 main and tiered-budget entries, 21 ablation entries, 18 semantic heterogeneity entries and 3 dropout stress entries. Some tables share runs. In particular, Llama FedIT in Table IV uses the same three dense controls as Table VIII. Count these once if pooling results.
- Tables VIII and IX use the restrictive initial Gamma prior (shape 0.01, rate 100) for the variational variants. Warm-up changes both controller initialization and the prior. In the separate dropout stress study, seed 42 uses ten Llama clients, threshold 5 and 1, 2 or 3 exclusions per round. There is no matched zero-dropout control.

## Checkpoint selection

The current trainer selects the earliest round with minimum validation loss (`val_loss`) for every method. It logs validation accuracy (`val_acc`) separately.

In [seed_metrics.csv](seed_metrics.csv), `selection_field` gives the criterion for the reported checkpoint. The [original export](https://github.com/YanDang/SecPFL/blob/1b2deaa91e89478507418e65d81dafbd8475f505/results/seed_metrics.csv) lacked this field for 35 entries. We filled these entries with `val_loss` after checking that each selected round was the first minimum in its validation loss history. This metadata correction leaves all rounds and scores unchanged.

Four archived Table IV entries record `val_acc` for Mistral-7B. The centralized LoRA checkpoint also minimizes validation loss. For SecPFL (τ = 3, seeds 41–43), the two criteria select different rounds.

## Communication and checks

- `tau` is the minimum number of supporters for an eligible rank. `support.csv` counts slots across the query and value projections in every layer. Divide eligible slots by total slots per round, then average those fractions per configuration. Across 45 rounds each, the rates are 47.84% and 23.39% for Llama at thresholds 2 and 3, and 40.65% for Mistral at threshold 3.
- In the tiered-budget experiment the simulator assigned common candidates for empty supports in 9 of 86 SecPFL rounds (32 module events). Only Llama seed 41 encountered this at or before its selected checkpoint. The strict protocol skips such slots. The budget results include the simulator fallback and are exploratory.
- Payloads use MiB per selected client. In the training tables the simulator assumes equal traffic in both directions for SecPFL and CA-PFL. CA-PFL counts nonzero scalars without position codes. SecPFL counts entire eligible slices and the controller. The latency estimates also include a full download of adapter and controller state. For equal link rates, seconds = local seconds + 8.388608 × (upload MiB + download MiB) / Mbps. Speedup is the FedIT time divided by the method time before rounding.
- The factor diagnostic uses cohort weights. Sparse aggregation instead normalizes within each support group. FLoRA and FedEx-LoRA have algebraic zeros under exact arithmetic. The other rows use recorded diagnostics. LoRA-FAIR is measured after correction.
- The Table XI CPU simulator runs five clients and the relay sequentially on one thread. Its timing includes key and share exchange, masking, recovery and the integer check. It excludes network transfer and model training. In Table XII, `N` counts clients, `c` bounds collusion, `d` counts dropouts, `k` is the controller graph connectivity parameter and `t_rec` is the share recovery threshold. Each trial checks 504 coordinates. Multiply the largest decoded error per configuration by 100,000 to obtain the values in Table XII's scaled units.
- The classifier in Table XIII uses 360 held-out digits per seed. The discrepancy for dynamic variants uses support weights over 36 rounds. Static controls have no reported discrepancy.

## Check the main six-task scores

Run this example from the repository root with Python 3. It uses the standard library and the CSV files only.

```python
import csv
import statistics
from pathlib import Path

def load_csv(name):
    with (Path("results") / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def key(row):
    return row["table"], row["backbone"], row["method"], row["tau"]

seeds = load_csv("seed_metrics.csv")
for row in load_csv("performance.csv"):
    scores = [float(s["six_task"]) for s in seeds if key(s) == key(row)]
    assert len(scores) == int(row["n"])
    assert abs(statistics.mean(scores) - float(row["six_task"])) <= 0.005001
    if len(scores) > 1:
        assert abs(statistics.stdev(scores) - float(row["six_task_sd"])) <= 0.005001
    print(key(row), row["six_task"], row["six_task_sd"])
```

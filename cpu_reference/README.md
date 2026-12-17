# CPU reference for Tables XI–XIII

The implementation and saved outputs come from the experiment server's `SecPFL_v31_review` directory. The journal revision retained these checks. The paired comparison driver and its 30 records come from the archived `v31/audit` directory. The public entry points use repository-relative imports and configurable model and data locations.

[secagg_protocol.py](secagg_protocol.py) simulates the clients and the relay in one process. Each client uses separate keys for masking and share delivery. Recovery shares cover the self-mask seed and the three parts of the private masking scalar (11, 11 and 10 bytes). AES-256-GCM protects the shares in transit through the simulated relay. The optional integer check compares the recovered sum with a direct sum before decoding. [round_audit.py](round_audit.py) handles warm-up aggregation and local diagnostics.

The [GPU training simulator](../src/secagg_protocol.py) and [its microbenchmark](../benchmarks/run_crypto_microbench.py) are separate. The paired comparison runs both implementations on the same synthetic inputs. It checks eligible decoded coordinates and does not establish equivalence of entire training trajectories.

## Original records

| Study | Driver | Server or audit output |
| --- | --- | --- |
| XI, five clients and adapter-shaped synthetic inputs | [full_protocol_cpu.py](full_protocol_cpu.py) | [18 timings](../results/cpu_reference/full_protocol.jsonl) |
| XII, 504 coordinates per recovery trial | [verify_v31.py](verify_v31.py) | [40 server trials](../results/cpu_reference/cpu_server.json) |
| Paired implementation comparison | [matched_protocol.py](matched_protocol.py) | [30 comparisons](../results/cpu_reference/matched_protocol.json) |
| XIII, digits with 1,437 training and 360 held-out examples | [training_check_cpu.py](training_check_cpu.py), [fixed_rank_cpu.py](fixed_rank_cpu.py) | [12 adaptive runs](../results/cpu_reference/training_check.jsonl), [6 static runs](../results/cpu_reference/fixed_rank.jsonl) |
| FP32 integration, five clients, two training rounds per model | [llm_integration_cpu.py](llm_integration_cpu.py) | [4 training rounds](../results/cpu_reference/llm_smoke.jsonl), [client warm-up log excerpts](../results/cpu_reference/llm_warmup.txt) |

Table XI reports the mean and sample standard deviation over seeds 41–43. Its times include all five clients and the relay on one CPU thread. They depend on the machine. For Table XII, [cpu_recovery.csv](../results/cpu_recovery.csv) records the local run. The server run agrees on integer recovery and the group maxima at the reported precision. Small floating-point differences remain in individual records.

The LLM log has one JSON row per training round. Warm-up runs through the same checked aggregator. The archive has no separate JSON rows for the two warm-up sums.

## Commands

Run from the repository root after installing [the dependencies](../requirements.txt). Use separate processes to keep the two aggregation modules distinct. Leave Python assertions enabled.

```bash
out=$(mktemp -d)
echo "$out"
python3 cpu_reference/full_protocol_cpu.py > "$out/full_protocol.jsonl"
python3 cpu_reference/verify_v31.py > "$out/cpu.json"
python3 cpu_reference/matched_protocol.py > "$out/matched_protocol.json"
python3 cpu_reference/training_check_cpu.py > "$out/training_check.jsonl"
python3 cpu_reference/fixed_rank_cpu.py > "$out/fixed_rank.jsonl"
```

The optional FP32 check needs sufficient CPU RAM for the model, offline model weights and the training splits. It uses the first five examples from each of OpenBookQA and CommonsenseQA. Point the Arrow variables to the original training files or omit them to use the local dataset cache.

```bash
export SECPFL_LLAMA_PATH=/path/to/Llama-3.2-3B
export SECPFL_MISTRAL_PATH=/path/to/Mistral-7B-v0.3
export SECPFL_OBQA_TRAIN_ARROW=/path/to/openbookqa-train.arrow
export SECPFL_CSQA_TRAIN_ARROW=/path/to/commonsense_qa-train.arrow
python3 cpu_reference/llm_integration_cpu.py > "$out/llm_smoke.jsonl" 2> "$out/llm_smoke.log"
```

import torch
import torch.nn.functional as F
from tqdm import tqdm

NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def _normalize_label(lbl: str) -> str:
    s = str(lbl).strip().upper()
    return NUM_TO_LETTER.get(s, s)


def _format_mcq_sample(sample, dataset_name: str):
    """Build (prompt, ground_truth_letter, valid_candidates) for multiple-choice benchmarks."""
    if dataset_name == "obqa":
        q = sample["question_stem"]
        choices = sample["choices"]
        fact1 = sample["fact1"]
        gt = _normalize_label(sample["answerKey"])
        prompt = f"Question: {q}\n"
        cands = []
        for label, text in zip(choices["label"], choices["text"]):
            nl = _normalize_label(label)
            cands.append(nl)
            prompt += f"{nl}. {text}\n"
        prompt += f"Because {fact1}\nAnswer:"
        return prompt, gt, cands

    if dataset_name == "csqa":
        q = sample["question"]
        choices = sample["choices"]
        concept = sample["question_concept"]
        gt = _normalize_label(sample["answerKey"])
        prompt = f"Question: {q}\n"
        cands = []
        for label, text in zip(choices["label"], choices["text"]):
            nl = _normalize_label(label)
            cands.append(nl)
            prompt += f"{nl}. {text}\n"
        prompt += f"Question concept: {concept}\nAnswer:"
        return prompt, gt, cands

    if dataset_name in ("arce", "arcc"):
        q = sample["question"]
        choices = sample["choices"]
        gt = _normalize_label(sample["answerKey"])
        prompt = f"Question: {q}\n"
        cands = []
        for label, text in zip(choices["label"], choices["text"]):
            nl = _normalize_label(label)
            cands.append(nl)
            prompt += f"{nl}. {text}\n"
        prompt += "Answer:"
        return prompt, gt, cands

    return None, None, None


def _eval_boolq(eval_model, tokenizer, dataset, batch_size=8, max_length=512, max_samples=None, quiet=False):
    """Standard lm-evaluation-harness BoolQ evaluation (Yes/No logits)."""
    device = next(eval_model.parameters()).device
    yes_ids = list({tokenizer.encode(t, add_special_tokens=False)[-1] for t in (" yes", " Yes", "yes", "Yes")})
    no_ids = list({tokenizer.encode(t, add_special_tokens=False)[-1] for t in (" no", " No", "no", "No")})

    n_limit = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    items = []
    for idx in range(n_limit):
        s = dataset[idx]
        prompt = f"{s['passage']}\nQuestion: {s['question']}?\nAnswer:"
        items.append((prompt, bool(s["answer"])))

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    total = 0
    try:
        ranges = range(0, len(items), batch_size)
        iterator = ranges if quiet else tqdm(ranges, desc="Eval boolq", leave=False)
        for start in iterator:
            chunk = items[start : start + batch_size]
            enc = tokenizer(
                [x[0] for x in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            with torch.no_grad():
                last_logits = eval_model(**enc).logits[:, -1, :].float().cpu()
            for row_i, (_, gt_bool) in enumerate(chunk):
                lg = last_logits[row_i]
                sy = max(lg[tid].item() for tid in yes_ids)
                sn = max(lg[tid].item() for tid in no_ids)
                if (sy > sn) == gt_bool:
                    correct += 1
                total += 1
    finally:
        tokenizer.padding_side = orig_padding_side

    acc = correct / max(total, 1)
    print(f"  [Eval boolq] Accuracy: {acc * 100.0:.2f}% ({correct}/{total})")
    return acc


def _eval_winog_loglikelihood(eval_model, tokenizer, dataset, batch_size=8, max_length=512, max_samples=None, quiet=False):
    """
    Standard lm-evaluation-harness WinoGrande partial log-likelihood scoring:
      Split sentence at '_' -> compare log P(suffix | prefix + option1) vs log P(suffix | prefix + option2).
    Batched with right-padding for fast GPU throughput.
    """
    device = next(eval_model.parameters()).device
    n_limit = len(dataset) if max_samples is None else min(len(dataset), max_samples)

    pairs = []  # (full_ids_1, start_1, full_ids_2, start_2, gt_idx)
    for idx in range(n_limit):
        s = dataset[idx]
        ans = str(s.get("answer", "")).strip()
        if ans not in ("1", "2"):
            continue
        sent = s["sentence"]
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        gt_idx = 0 if ans == "1" else 1

        encoded_pair = []
        for opt in (s["option1"], s["option2"]):
            ctx = prefix + opt
            full = ctx + suffix
            ctx_ids = tokenizer(ctx, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
            start_pos = min(len(ctx_ids), max(len(full_ids) - 1, 1))
            encoded_pair.append((full_ids, start_pos))
        pairs.append((encoded_pair[0][0], encoded_pair[0][1], encoded_pair[1][0], encoded_pair[1][1], gt_idx))

    if not pairs:
        print("  [Eval winog] No valid labeled samples found!")
        return 0.0

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    correct = 0
    total = 0

    # Process batch_size pairs (= 2 * batch_size sequences) per forward pass
    ranges = range(0, len(pairs), batch_size)
    iterator = ranges if quiet else tqdm(ranges, desc="Eval winog", leave=False)
    for start in iterator:
        chunk = pairs[start : start + batch_size]
        seqs = []
        starts = []
        for f1, s1, f2, s2, _ in chunk:
            seqs.append(f1)
            starts.append(s1)
            seqs.append(f2)
            starts.append(s2)

        max_len = max(len(x) for x in seqs)
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row_i, seq in enumerate(seqs):
            L = len(seq)
            input_ids[row_i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_i, :L] = 1

        with torch.no_grad():
            logits = eval_model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            ).logits.float()
            log_probs = F.log_softmax(logits, dim=-1).cpu()

        for pair_i, (_, _, _, _, gt_idx) in enumerate(chunk):
            ll_scores = []
            for opt_i in (0, 1):
                r = 2 * pair_i + opt_i
                seq = seqs[r]
                st = starts[r]
                ll = 0.0
                for pos in range(st, len(seq)):
                    ll += log_probs[r, pos - 1, seq[pos]].item()
                ll_scores.append(ll)
            pred_idx = 0 if ll_scores[0] > ll_scores[1] else 1
            if pred_idx == gt_idx:
                correct += 1
            total += 1

    acc = correct / max(total, 1)
    print(f"  [Eval winog] Accuracy: {acc * 100.0:.2f}% ({correct}/{total})")
    return acc


def run_evaluation(
    model,
    tokenizer,
    dataset,
    dataset_name="obqa",
    batch_size=8,
    max_length=512,
    max_samples=None,
    quiet=False,
):
    """Unified lm-eval aligned evaluation across BoolQ, WinoGrande, ARC-e, ARC-c, CSQA, OBQA."""
    model.eval()
    eval_model = model.base_model if hasattr(model, "base_model") else model

    if dataset_name == "winog":
        return _eval_winog_loglikelihood(
            eval_model, tokenizer, dataset, batch_size=batch_size, max_length=max_length, max_samples=max_samples, quiet=quiet
        )
    if dataset_name == "boolq":
        return _eval_boolq(
            eval_model, tokenizer, dataset, batch_size=batch_size, max_length=max_length, max_samples=max_samples, quiet=quiet
        )

    device = next(eval_model.parameters()).device
    all_letters = ["A", "B", "C", "D", "E"]
    candidate_token_ids = {}
    for ans in all_letters:
        id_sp = tokenizer.encode(" " + ans, add_special_tokens=False)[-1]
        id_no = tokenizer.encode(ans, add_special_tokens=False)[-1]
        candidate_token_ids[ans] = list({id_sp, id_no})

    items = []
    n_limit = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    for idx in range(n_limit):
        prompt, gt, cands = _format_mcq_sample(dataset[idx], dataset_name)
        if prompt is not None and gt in cands:
            items.append((prompt, gt, cands))

    if not items:
        print(f"  [Eval {dataset_name:5s}] No valid labeled samples found!")
        return 0.0

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct_count = 0
    total_count = 0
    try:
        ranges = range(0, len(items), batch_size)
        iterator = ranges if quiet else tqdm(ranges, desc=f"Eval {dataset_name}", leave=False)
        for start in iterator:
            chunk = items[start : start + batch_size]
            prompts = [x[0] for x in chunk]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            with torch.no_grad():
                last_logits = eval_model(**enc).logits[:, -1, :].float().cpu()

            for row_i, (_, gt, cands) in enumerate(chunk):
                row_logits = last_logits[row_i]
                best_ans = None
                best_score = -float("inf")
                for ans in cands:
                    score = max(row_logits[tid].item() for tid in candidate_token_ids[ans])
                    if score > best_score:
                        best_score = score
                        best_ans = ans
                if best_ans == gt:
                    correct_count += 1
                total_count += 1
    finally:
        tokenizer.padding_side = orig_padding_side

    accuracy = correct_count / max(total_count, 1)
    print(f"  [Eval {dataset_name:5s}] Accuracy: {accuracy * 100.0:.2f}% ({correct_count}/{total_count})")
    return accuracy

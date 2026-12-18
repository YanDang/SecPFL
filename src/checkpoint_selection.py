"""Shared checkpoint policy for training, evaluation and batch launchers."""

import json
import math
from pathlib import Path


SELECTION_METRIC = "val_loss"
DEFAULT_PATIENCE = 10


def selection_args():
    """Use the trainer defaults in every benchmark and matched-rate run."""
    return ["--select_by", SELECTION_METRIC, "--patience", str(DEFAULT_PATIENCE)]


class MinimumLoss:
    """Keep the first strictly lowest validation loss and stop after a plateau."""

    def __init__(self, patience=DEFAULT_PATIENCE):
        if patience < 1:
            raise ValueError("patience must be positive")
        self.patience = patience
        self.best_round = 0
        self.val_loss_min = math.inf
        self.counter = 0

    @property
    def early_stop(self):
        return self.counter >= self.patience

    def update(self, round_number, val_loss):
        loss = float(val_loss)
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite validation loss at round {round_number}")
        if loss < self.val_loss_min:
            self.best_round = round_number
            self.val_loss_min = loss
            self.counter = 0
            return True
        self.counter += 1
        return False


def check_selection(args, rounds, best_round, source):
    """Reject missing metadata or a checkpoint selected with a different rule."""
    if args.get("select_by") != SELECTION_METRIC or not rounds:
        raise ValueError(f"{source}: missing loss-selection evidence or incompatible metric. "
                         "Use a fresh output directory for a new run.")
    tracker = MinimumLoss()
    for number, row in enumerate(rounds, 1):
        if row.get("round") != number:
            raise ValueError(f"{source}: incomplete or unordered round history")
        improved = tracker.update(number, row["val_loss"])
        if "is_best" in row and row["is_best"] != improved:
            raise ValueError(f"{source}: inconsistent checkpoint flag at round {number}")
    if tracker.best_round != best_round:
        raise ValueError(f"{source}: saved round {best_round} differs from minimum-loss "
                         f"round {tracker.best_round}. Use a fresh output directory.")
    return tracker


def completed_run(out_dir, extra):
    """Skip an existing job only if its saved checkpoint matches the request."""
    path = Path(out_dir) / "results.json"
    if not path.is_file():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    args = data.get("args", {})
    check_selection(args, data.get("rounds"), data.get("best_round"), path)
    for flag in ("--lr", "--patience"):
        if flag in extra:
            requested = float(extra[extra.index(flag) + 1])
            stored = args.get(flag[2:])
            if stored is None or float(stored) != requested:
                raise ValueError(f"{path} has {flag}={stored}, expected {requested}. "
                                 "Set SECPFL_EXP_ROOT to a new directory.")
    return True


def read_saved_run(directory):
    """Validate the logged selection before reusing best_model.pt for evaluation."""
    root = Path(directory)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    log = root / "round_metrics.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    marked = [r["round"] for r in rows if r.get("is_best")]
    path = root / "results.json"
    saved_round = marked[-1] if marked else None
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        saved_round = report.get("best_round")
        check_selection(report.get("args", {}), report.get("rounds"), saved_round, path)
        if [(r["round"], r["val_loss"]) for r in report["rounds"]] != [
                (r["round"], r["val_loss"]) for r in rows]:
            raise ValueError(f"{path}: validation history differs from {log}")
    tracker = check_selection(config["args"], rows, saved_round, log)
    if not (root / "best_model.pt").is_file():
        raise FileNotFoundError(root / "best_model.pt")
    return rows, tracker

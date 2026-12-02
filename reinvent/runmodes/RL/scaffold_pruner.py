"""Scaffold pruning for LibInvent-RL.

The pruner maintains a moving average (EMA) score for each scaffold and,
following a warm-up phase, determines which entry in the scaffold list
should be removed. It has no dependency on REINVENT or Torch—relying
solely on lists and numerical values—which allows it to be tested
using synthetic data.

Fixed rules:
- At most one entry (the worst-performing one) is removed per step.
- Each removal is followed by a cooldown period during which no
evaluations take place.
"""

import csv

import numpy as np

import logging
import time

logger = logging.getLogger(__name__)


class ScaffoldPruner:
    """Removes scaffold variants that perform significantly worse than the best one over several steps.

    scaffolds:    Original lines from the .smi file (with numbers at the attachment points)
    normalize:    A function that converts strings into a standardized format
    (e.g., by removing numbers) so that samples and lines can be matched
    alpha:        Weight assigned to the most recent step in the moving average (0 < alpha <= 1)
    warmup:       Number of steps before any scaffolds are removed
    cooldown:     Number of steps to wait after a removal before resuming evaluation;
    if set to None, it defaults to the same value as 'warmup'
    margin:       Allowed deviation from the best-performing scaffold (>= 0)
    patience:     Number of consecutive evaluation steps a scaffold must remain below the
    threshold before it is removed (1 = immediate removal)
    min_keep:     Lower limit for the number of active scaffolds; serves as a safeguard rather than a strict constraint
    min_samples:  Total number of valid samples required before a scaffold is evaluated
    aggregate:    Method for aggregation: "mean" (average of all valid samples in a step) or
    "top" (average of the best-performing samples in a step)
    top_fraction: The proportion of top-performing samples to consider when aggregate="top"
    samples_csv:  Path to a log file for all samples (None = no logging); 
    if the file already exists, it will be overwritten upon startup
    """

    def __init__(
        self,
        scaffolds,
        normalize=None,
        alpha=0.1,
        warmup=30,
        margin=0.2,
        patience=1,
        min_keep=1,
        min_samples=1,
        aggregate="mean",
        top_fraction=0.25,
        samples_csv=None,
        cooldown=None,
    ):
        if not 0 < alpha <= 1:
            raise ValueError("alphahas to be between (0, 1]")
        if margin < 0:
            raise ValueError("margin must not be negative")
        if patience < 1:
            raise ValueError("patience has to be at least 1")
        if min_keep < 1:
            raise ValueError("min_keep has to be at least 1")
        if aggregate not in ("mean", "top"):
            raise ValueError("aggregate has to be 'mean' or 'top'")
        if not 0 < top_fraction <= 1:
            raise ValueError("top_fraction to be between (0, 1]")
        if cooldown is not None and cooldown < 0:
            raise ValueError("cooldown must not be negative")

        self.normalize = normalize or (lambda s: s)
        self.alpha = alpha
        self.warmup = warmup
        self.cooldown = warmup if cooldown is None else cooldown
        self.margin = margin
        self.patience = patience
        self.min_keep = min_keep
        self.min_samples = min_samples
        self.aggregate = aggregate
        self.top_fraction = top_fraction
        self.samples_csv = samples_csv

        self.active = list(scaffolds)  # create a list (called self.active) with the input of the scaffolds-list, the order of the scaffolds is preserved, to avoid deleting wrong scaffolds in the original list
        self.ema = {}  # normalized scaffold -> sliding value
        self.n_samples = {}  # normalized scaffold -> Total number of valid samples
        self.below_streak = {}  # Original parts -> evaluated steps in sequence below the threshold
        self.last_removal_step = None  # Step of the final removal
        self.history = []  # (step, removed lines)

        if self.samples_csv:
            with open(self.samples_csv, "w", newline="") as f:
                csv.writer(f).writerow(["step", "scaffold", "score", "valid", "ema", "max_ema", "threshold", "streak", "candidate", "pruned"])          

    def _step_value(self, vals):
        """Calculates the mean of the valid scores for a scaffold in a single step"""
        if self.aggregate == "mean":
            return float(np.mean(vals))
        k = max(1, int(np.ceil(len(vals) * self.top_fraction)))
        return float(np.mean(np.sort(vals)[-k:]))

    def _write_rows(self, rows):
        with open(self.samples_csv, "a", newline="") as f:
            csv.writer(f).writerows(rows)

    def update(self, sampled_scaffolds, scores, valid_mask, step):
        """Processes an RL step. Returns True if a line has been removed."""
        t0 = time.perf_counter()
        logger.info("pruner step=%d: %d samples, %d active lines",
                    step, len(sampled_scaffolds), len(self.active))
        per_scaffold = {}
        rows = []

        # 1) Each sample can be assigned to its original scaffold.
        for scaf, sc, ok in zip(sampled_scaffolds, scores, valid_mask):
            key = self.normalize(scaf)
            good = bool(ok) and not np.isnan(sc)
            rows.append((key, float(sc), int(good)))
            if good:
                per_scaffold.setdefault(key, []).append(sc)



        # 2) For each Scaffold: Score-Value for this step, used to calculate the moving average. 
        #    This runs continuously, including during warm-up and cool-down.
        for key, vals in per_scaffold.items():
            m = self._step_value(vals)
            old = self.ema.get(key, m)
            self.ema[key] = (1 - self.alpha) * old + self.alpha * m
            self.n_samples[key] = self.n_samples.get(key, 0) + len(vals)

          # 3) to 7) see def _decide 
        removed, info = self._decide(step)

        # 8) Protocol: one line for each sample, EMA and the corresponding decision regarding the scaffold.
        if self.samples_csv:
            out = []
            for key, sc, good in rows:
                d = info.get(key, {})
                out.append((
                    step, key, sc, good,
                    self.ema.get(key, ""),       # EMA after this Step
                    d.get("max_ema", ""),        # empty = not evaluated in this step
                    d.get("threshold", ""),
                    d.get("streak", ""),
                    d.get("candidate", ""),
                    d.get("pruned", ""),
                ))
            self._write_rows(out)

        logger.info("pruner step=%d finished in %.3fs, removed=%s",
                    step, time.perf_counter() - t0, removed)
        return removed         

    def _decide(self, step):
        """Steps 3) to 7). Returns (removed, info). 

        info: normalized scaffold -> {max_ema, threshold, streak, candidate, pruned}. 
        If info is empty, no evaluation took place during this step.
        """
        info = {}

        # 3) No decisions during the warmup phase and after pruning (during cooldown phase). 
        if step < self.warmup:
            logger.info("pruner step=%d: Warm-up (<%d)", step, self.warmup)
            return False, info

        if self.last_removal_step is not None and step < self.last_removal_step + self.cooldown:
            logger.info("pruner step=%d: Cooldown until Step %d",
                        step, self.last_removal_step + self.cooldown)
            return False, info

        # 4) Only lines with a sufficient number of measured values ​​can be compared.
        known = {}
        for line in self.active:
            key = self.normalize(line)
            if key in self.ema and self.n_samples.get(key, 0) >= self.min_samples:
                known[line] = self.ema[key]

        if len(known) < 2:
            logger.info("pruner step=%d: nur %d vergleichbare Zeilen", step, len(known))
            return False, info

        # 5) If a scaffold is below the threshold the streak counts upward: a recovery resets it.
        max_ema = max(known.values())
        threshold = max_ema - self.margin
        candidates = []

        for line, value in known.items():
            if value < threshold:
                self.below_streak[line] = self.below_streak.get(line, 0) + 1
                is_candidate = self.below_streak[line] >= self.patience
                if is_candidate:
                    candidates.append(line)

            else:
                self.below_streak[line] = 0
                is_candidate = False

            info[self.normalize(line)] = {
                "max_ema": max_ema,
                "threshold": threshold,
                "streak": self.below_streak[line],
                "candidate": int(is_candidate),
                "pruned": 0,
            }

        logger.info("pruner step=%d: max_ema=%.3f threshold=%.3f streaks=%s candidates=%d",
                    step, max_ema, threshold,
                    {self.normalize(l)[:20]: self.below_streak[l] for l in known},
                    len(candidates)) 

        # 6) At most ONE line is pruned: the worst one, and never below min_keep.
        if not candidates or len(self.active) <= self.min_keep:
            return False, info

        worst = min(candidates, key=lambda line: known[line])
        logger.warning("pruner step=%d: REMOVED %s (ema=%.3f)", step, worst, known[worst])
        self.history.append((step, [worst]))
        self.active = [line for line in self.active if line != worst]
        info[self.normalize(worst)]["pruned"] = 1

        # 7) Restart: Thresholds and streaks no longer apply after removal.
        self.below_streak.clear()
        self.last_removal_step = step

        return True, info
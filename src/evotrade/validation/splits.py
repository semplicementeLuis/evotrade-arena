"""Purged walk-forward and holdout out-of-sample splitters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single purged walk-forward or holdout fold with strict train/test embargo gap.

    Supports both attribute access (`.train_start`, `.train_end`, `.test_start`,
    `.test_end`, `.train_indices`, `.test_indices`) and 2-tuple indexing (`fold[0]`,
    `fold[1]`), returning `range` objects of 0-based bar indices.
    """

    fold_idx: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    embargo_candles: int = 120

    def __post_init__(self) -> None:
        if self.fold_idx < 0:
            raise ValueError(f"fold_idx must be >= 0, got {self.fold_idx}")
        if self.train_start < 0 or self.train_end < self.train_start:
            raise ValueError(
                f"Invalid train bounds [{self.train_start}, {self.train_end}]"
            )
        if self.test_end < self.test_start:
            raise ValueError(
                f"Invalid test bounds [{self.test_start}, {self.test_end}]"
            )
        if self.embargo_candles < 1:
            raise ValueError(f"embargo_candles must be >= 1, got {self.embargo_candles}")
        gap = self.test_start - self.train_end - 1
        if gap < self.embargo_candles:
            raise ValueError(
                f"Purged embargo violated: purged bars ({gap}) = test_start ({self.test_start}) - "
                f"train_end ({self.train_end}) - 1 < {self.embargo_candles}"
            )

    @property
    def train_indices(self) -> range:
        """Inclusive-end 0-based index range for training bars."""
        return range(self.train_start, self.train_end + 1)

    @property
    def test_indices(self) -> range:
        """Inclusive-end 0-based index range for out-of-sample test bars."""
        return range(self.test_start, self.test_end + 1)

    @property
    def train_size(self) -> int:
        return self.train_end - self.train_start + 1

    @property
    def test_size(self) -> int:
        return self.test_end - self.test_start + 1

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> range:
        if idx == 0:
            return self.train_indices
        if idx == 1:
            return self.test_indices
        raise IndexError(f"WalkForwardFold index out of range: {idx}")


def walk_forward_splits(
    total_bars: int | None = None,
    n_folds: int = 4,
    embargo: int = 120,
    *,
    n_bars: int | None = None,
    embargo_candles: int | None = None,
    min_train_bars: int = 60,
    min_test_bars: int = 30,
    expanding: bool = True,
) -> list[WalkForwardFold]:
    """Generate purged expanding or rolling walk-forward splits with strict embargo gap.

    Between the last training index `train_end` and the first test index `test_start`,
    exactly `eff_embargo` bars are purged so `test_start = train_end + 1 + eff_embargo`.
    """
    eff_total = total_bars if total_bars is not None else n_bars
    if eff_total is None:
        raise ValueError("total_bars (or n_bars) must be provided")
    eff_total = int(eff_total)
    eff_folds = int(n_folds)
    eff_embargo = int(embargo_candles if embargo_candles is not None else embargo)

    if eff_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {eff_folds}")
    if eff_embargo < 1:
        raise ValueError(f"embargo must be >= 1, got {eff_embargo}")
    if min_train_bars < 1 or min_test_bars < 1:
        raise ValueError("min_train_bars and min_test_bars must be >= 1")

    min_required = min_train_bars + eff_embargo + eff_folds * min_test_bars
    if eff_total < min_required:
        raise ValueError(
            f"Insufficient total_bars={eff_total} for {eff_folds} purged walk-forward folds "
            f"(need >= {min_required} with embargo={eff_embargo})"
        )

    initial_train = max(min_train_bars, (eff_total - eff_embargo) // (eff_folds + 1))
    remaining_for_tests = eff_total - initial_train - eff_embargo
    test_size = remaining_for_tests // eff_folds
    if test_size < min_test_bars:
        initial_train = min_train_bars
        remaining_for_tests = eff_total - initial_train - eff_embargo
        test_size = remaining_for_tests // eff_folds

    if test_size < min_test_bars:
        raise ValueError(
            f"Computed test_size={test_size} < min_test_bars={min_test_bars} "
            f"for total_bars={eff_total}"
        )

    folds: list[WalkForwardFold] = []
    first_test_start = initial_train + eff_embargo
    for k in range(eff_folds):
        test_start = first_test_start + k * test_size
        test_end = (
            eff_total - 1 if k == eff_folds - 1 else (test_start + test_size - 1)
        )
        train_end = test_start - 1 - eff_embargo
        train_start = 0 if expanding else max(0, train_end - initial_train + 1)
        folds.append(
            WalkForwardFold(
                fold_idx=k,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                embargo_candles=eff_embargo,
            )
        )
    return folds


purged_walk_forward_splits = walk_forward_splits


def holdout_oos_split(
    total_bars: int | None = None,
    oos_fraction: float = 0.25,
    embargo: int = 120,
    *,
    n_bars: int | None = None,
    embargo_candles: int | None = None,
    min_train_bars: int = 60,
    min_oos_bars: int = 60,
) -> WalkForwardFold:
    """Create a single purged train/OOS holdout split with >= embargo purged bars."""
    eff_total = total_bars if total_bars is not None else n_bars
    if eff_total is None:
        raise ValueError("total_bars (or n_bars) must be provided")
    eff_total = int(eff_total)
    eff_embargo = int(embargo_candles if embargo_candles is not None else embargo)
    if eff_embargo < 1:
        raise ValueError(f"embargo must be >= 1, got {eff_embargo}")
    if not (0.0 < oos_fraction < 1.0):
        raise ValueError(f"oos_fraction must be in (0, 1), got {oos_fraction}")

    min_required = min_train_bars + eff_embargo + min_oos_bars
    if eff_total < min_required:
        raise ValueError(
            f"Insufficient total_bars={eff_total} for holdout split (need >= {min_required})"
        )

    raw_oos = max(min_oos_bars, int(round(eff_total * oos_fraction)))
    max_oos = eff_total - min_train_bars - eff_embargo
    oos_len = min(raw_oos, max_oos)
    test_start = eff_total - oos_len
    train_end = test_start - 1 - eff_embargo
    return WalkForwardFold(
        fold_idx=0,
        train_start=0,
        train_end=train_end,
        test_start=test_start,
        test_end=eff_total - 1,
        embargo_candles=eff_embargo,
    )


__all__ = [
    "WalkForwardFold",
    "holdout_oos_split",
    "purged_walk_forward_splits",
    "walk_forward_splits",
]

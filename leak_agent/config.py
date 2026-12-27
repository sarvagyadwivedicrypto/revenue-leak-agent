"""Every number that changes the results lives here, with the reason for it."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Settings:
    # A shop needs some history before we can say what is normal for it.
    min_bills: int = 8
    min_history_days: int = 140

    # "Stopped": how many bills should have come during the silence, and the
    # shortest silence worth a call.
    stopped_missed_bills: float = 4.0
    stopped_min_days: int = 30

    # The two thresholds below marked (*) were chosen with planted leaks
    # (see simulate.py), never with the answer file.

    # "Lost group": bills with this group that should have come but did not.
    lost_group_missed_bills: float = 5.0  # (*)
    lost_group_min_share: float = 0.05

    # "Shrinking": size of the drop, and how clearly it stands above the
    # shop's own month-to-month noise.
    shrinking_min_drop: float = 0.25
    shrinking_min_score: float = 3.5  # (*)

    # The recent window used for "how much is being lost each month".
    recent_weeks: int = 12


DEFAULTS = Settings()

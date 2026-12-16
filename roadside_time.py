from datetime import datetime, timedelta, timezone
from pathlib import Path

EST = timezone(timedelta(hours=-5), "EST")


def est_now():
    return datetime.now(EST)


def est_from_timestamp(timestamp):
    return datetime.fromtimestamp(timestamp, EST)


def to_est(value):
    return value.astimezone(EST)


def parse_est(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=EST) if parsed.tzinfo is None else to_est(parsed)


def est_time_tuple(timestamp):
    return est_from_timestamp(timestamp).timetuple()


def create_batch_directory(parent):
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    name = f"batch_{est_now():%Y_%m_%d_%H_%M_%S}"
    candidate = parent / name
    suffix = 2
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = parent / f"{name}_{suffix:02d}"
            suffix += 1

"""Job list of the GitHub Actions workflow rocket-jobs, read from configs/rocket_jobs.yaml.

  python scripts/rocket_jobs.py matrix      # [{"name", "run", "os"}, ...] as JSON
  python scripts/rocket_jobs.py after       # shell lines that run once, with the results of all jobs in place

An entry has ``name`` and ``run``, optionally ``os: windows-latest`` (PicoGK) and ``over``: lists of values; the entry is repeated
for every combination, with {key} replaced in ``name`` and ``run``.
"""

import itertools
import json
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rocket_jobs.yaml"


def jobs(config: dict) -> list[dict[str, str]]:
    out = []
    for e in config["jobs"]:
        over = e.get("over", {})
        for values in itertools.product(*over.values()):
            d = dict(zip(over, values, strict=True))
            out.append({"name": e["name"].format(**d), "run": e["run"].format(**d), "os": e.get("os", "ubuntu-latest")})
    names = [j["name"] for j in out]
    if len(set(names)) < len(names) or len(out) > 256:
        raise ValueError("job names must be unique, at most 256 jobs")
    return out


if __name__ == "__main__":
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if sys.argv[1:] == ["matrix"]:
        print(json.dumps(jobs(c)))
    elif sys.argv[1:] == ["after"]:
        print("\n".join(c.get("after") or []))
    else:
        raise SystemExit(__doc__)

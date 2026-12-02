"""Reuse managed configuration identities and strict current CSV reading."""

from dataclasses import dataclass
import json
from pathlib import Path

from MTS_Management.config import Config
from MTS_Management.data import read_macros
from MTS_Management.run_records import read_run


@dataclass(frozen=True)
class Run:
    folder: Path
    config: Config
    manifest: dict
    termination: dict | None

    @classmethod
    def read(cls, folder):
        folder = Path(folder).resolve()
        config, manifest = read_run(folder)
        path = folder / "termination.json"
        termination = json.loads(path.read_text())["termination"] if path.exists() else None
        return cls(folder, config, manifest, termination)

    def macros(self, *, allow_incomplete_tail=False):
        return read_macros(self.folder / "macroData.csv", allow_incomplete_tail=allow_incomplete_tail)


def accepted_macro_rows(rows, folder, *, partial):
    """Keep contiguous accepted steps, removing a verifiable failed-step suffix."""
    if not rows or "completed_steps" not in rows[0]:
        return rows
    for index, row in enumerate(rows):
        if int(row["completed_steps"]) == index:
            continue
        if partial and index:
            accepted = rows[index - 1]
            counters = ("completed_steps", "plastic_steps", "elastic_steps")
            if {"load_step", *counters} <= accepted.keys():
                attempted_step = str(int(accepted["load_step"]) + 1)
                if all(tail["load_step"] == attempted_step
                       and all(tail[key] == accepted[key] for key in counters)
                       for tail in rows[index:]):
                    return rows[:index]
        raise ValueError(f"Expected initialization followed by contiguous steps: {folder}")
    return rows


def discover(root):
    """Read a run or immediate managed children; never recurse into large logs."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    folders = [root] if (root / "manifest.json").exists() else sorted(
        p.parent for p in root.glob("*/manifest.json"))
    runs = [Run.read(folder) for folder in folders]
    hashes = [r.config.config_hash for r in runs]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate configurations in data root; choose one run per configuration")
    return runs

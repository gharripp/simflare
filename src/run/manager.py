"""Run directory management — create, stamp, and reload run directories."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml


RUNS_ROOT = Path('/data/common/raffael.wendlinger/simflare/runs')


@dataclass
class RunContext:
    """Handle on a single run directory."""
    run_id: str
    run_dir: Path
    _config: dict = field(default_factory=dict, repr=False)

    def path(self, filename: str) -> Path:
        """Return run_dir / filename."""
        return self.run_dir / filename

    def write_config(self, config: dict) -> None:
        """Write config.yaml to the run directory."""
        self._config = config
        out = self.run_dir / 'config.yaml'
        with open(out, 'w') as fh:
            yaml.safe_dump(config, fh, default_flow_style=False, sort_keys=False)

    def write_metadata(self, meta: dict) -> None:
        """Write metadata.json to the run directory."""
        out = self.run_dir / 'metadata.json'
        with open(out, 'w') as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def from_config(cls, config_path: str | Path) -> 'RunContext':
        """Reload a RunContext from an existing config.yaml (for reruns)."""
        config_path = Path(config_path)
        with open(config_path) as fh:
            config = yaml.safe_load(fh)
        run_dir = config_path.parent
        return cls(run_id=config.get('run_id', run_dir.name),
                   run_dir=run_dir, _config=config)


def create_run_dir(
    task: str,
    config_tag: str,
    brief_tag: str,
    runs_root: str | Path = RUNS_ROOT,
) -> RunContext:
    """Create a timestamped run directory and return a RunContext.

    Directory: <runs_root>/<task>/<YYYYMMDDTHHMMSS>_<config_tag>_<brief_tag>/

    Parameters
    ----------
    task:
        Workflow name, e.g. 'connection_length' or 'heat_flux'.
    config_tag:
        Short identifier for the configuration, e.g. 'star_flake'.
    brief_tag:
        Short human tag for this specific run, e.g. 'phi0.0' or '3x3'.
    """
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    run_id  = f'{ts}_{config_tag}_{brief_tag}'
    run_dir = Path(runs_root) / task / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return RunContext(run_id=run_id, run_dir=run_dir)


def build_metadata(
    run_id: str,
    input_json: str | Path | None = None,
    slurm_job_id: str | None = None,
    start_time: str | None = None,
    exit_code: int | None = None,
    extra: dict | None = None,
) -> dict:
    """Build a metadata dict for writing to metadata.json.

    Captures git commit, hostname, timing, and an optional SHA-256 of the
    input JSON so reruns can confirm the input hasn't changed.
    """
    meta: dict = {'run_id': run_id}

    # git provenance
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=str(Path(__file__).parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        dirty_flag = subprocess.check_output(
            ['git', 'status', '--porcelain'],
            cwd=str(Path(__file__).parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        meta['git_commit'] = commit
        meta['git_dirty']  = bool(dirty_flag)
    except Exception:
        meta['git_commit'] = None
        meta['git_dirty']  = None

    meta['hostname']      = os.uname().nodename
    meta['slurm_job_id']  = slurm_job_id or os.environ.get('SLURM_JOB_ID')
    meta['start_time']    = start_time
    meta['end_time']      = datetime.now(timezone.utc).isoformat()
    meta['exit_code']     = exit_code

    if input_json is not None:
        try:
            h = hashlib.sha256(Path(input_json).read_bytes()).hexdigest()
            meta['input_json_sha256'] = h
        except Exception:
            meta['input_json_sha256'] = None

    if extra:
        meta.update(extra)

    return meta


def load_config(config_path: str | Path) -> dict:
    """Load a config.yaml and return the dict."""
    with open(config_path) as fh:
        return yaml.safe_load(fh)

"""Where Cora keeps its data must not depend on where it was started from.

`cora connect` is started by another program - Claude Desktop, Claude Code, a scheduler -
from a directory of that program's choosing. The data directory used to be the relative
path "data", so a connector started that way opened a new, empty database beside the app
instead of the one `cora setup` had filled: it connected, answered, and reported no papers.

The path is fixed when `cora.config` is imported, so the honest reproduction starts a fresh
interpreter in another directory, the way an app does.
"""

import os
import subprocess
import sys
from pathlib import Path

from cora import config

REPO = Path(__file__).resolve().parent.parent


def _db_path(cwd, **env) -> Path:
    """The database a freshly started Cora would open from `cwd`."""
    clean = {k: v for k, v in os.environ.items() if k != "CORA_DATA_DIR"}
    out = subprocess.run(
        [sys.executable, "-c", "from cora import config; print(config.DB_PATH)"],
        cwd=cwd, env={**clean, "PYTHONPATH": str(REPO), **env},
        capture_output=True, text=True, check=True,
    )
    return Path(out.stdout.strip())


def test_the_database_is_the_same_wherever_cora_is_started(tmp_path):
    started_in_the_checkout = _db_path(REPO)
    started_by_an_app = _db_path(tmp_path)
    assert started_by_an_app == started_in_the_checkout == REPO / "data" / "cora.db"


def test_every_data_path_follows_the_data_directory():
    # One root, so the database, the snapshots, the manifest and the AnAge table cannot
    # end up in different places.
    assert config.DATA_DIR.is_absolute()
    for path in (config.DB_PATH, config.SNAPSHOT_DIR, config.MANIFEST_PATH, config.ANAGE_PATH):
        assert config.DATA_DIR in path.parents


def test_cora_data_dir_still_decides_when_it_is_set(tmp_path):
    chosen = tmp_path / "mine"
    assert _db_path(REPO, CORA_DATA_DIR=str(chosen)) == chosen / "cora.db"
    # A relative value is the caller's own choice of "relative to here", but it is made
    # absolute so that every message printing it says where the data really is.
    assert _db_path(tmp_path, CORA_DATA_DIR="mine").resolve() == (chosen / "cora.db").resolve()


def test_a_home_relative_cora_data_dir_is_expanded(tmp_path):
    # An app's config file has no shell to expand `~`; unexpanded, it is a folder literally
    # named "~" under wherever the app started Cora, which is the same empty database again.
    home = tmp_path / "home"
    got = _db_path(tmp_path, CORA_DATA_DIR="~/cora-data", HOME=str(home), USERPROFILE=str(home))
    assert got == home / "cora-data" / "cora.db"


def test_an_install_outside_a_checkout_gets_a_folder_per_user(tmp_path, monkeypatch):
    # Copied into site-packages there is no checkout to sit beside, and the working
    # directory is exactly what must not decide.
    package = tmp_path / "site-packages" / "cora"
    package.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert config.default_data_dir(package) == tmp_path / "home" / ".cora"


def test_a_checkout_keeps_its_data_beside_the_code(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'cora'\n", encoding="utf-8")
    package = tmp_path / "cora"
    package.mkdir()
    assert config.default_data_dir(package) == tmp_path / "data"

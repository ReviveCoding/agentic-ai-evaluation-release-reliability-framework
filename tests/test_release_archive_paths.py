import runpy
import zipfile
from pathlib import Path

import pytest


def test_archive_excludes_itself_and_generated_outputs(tmp_path):
    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/08_package_release.py"))
    package = module["package_release"]
    package.__globals__["ROOT_DIR"] = tmp_path
    (tmp_path / "README.md").write_text("Example", encoding="utf-8")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist/old.zip").write_bytes(b"test")
    archive = package(tmp_path / "bundle.zip")
    with zipfile.ZipFile(archive) as zf:
        assert zf.namelist() == ["agentic-eval-framework/README.md"]
    with pytest.raises(ValueError):
        package(tmp_path / "README.md")
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "Example"

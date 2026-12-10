import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("markdown")


def _build_module():
    path = Path(__file__).resolve().parent.parent / "site" / "build.py"
    spec = importlib.util.spec_from_file_location("site_build", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_site_builds_self_contained(tmp_path):
    index = _build_module().build(tmp_path)
    html = index.read_text()
    assert "<title>Teaching a Graph Neural Network" in html
    assert "raw.githubusercontent.com" not in html  # figures are copied next to the page
    for src in ("figures/model_diagram.png", "figures/v4_salsa.png"):
        assert f'src="{src}"' in html and (tmp_path / src).exists()
    assert "{{" not in html  # every placeholder filled
    assert '<div class="table"><table>' in html
    assert 'id="version-4-how-does-it-compare-with-published-models"' in html  # nav link target

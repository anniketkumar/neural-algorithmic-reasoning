"""Build the project website from the blog post.

    pip install markdown pyyaml
    python site/build.py --out _site

Turns ``blog/teaching-gnns-to-run-algorithms.md`` into one self-contained page,
``_site/index.html``, with the figures it uses copied next to it (links to them on
raw.githubusercontent.com become local paths). ``.github/workflows/pages.yml`` runs this
on every push to main and publishes ``_site`` to GitHub Pages.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
from pathlib import Path

import markdown
import yaml

ROOT = Path(__file__).resolve().parent.parent
POST = ROOT / "blog" / "teaching-gnns-to-run-algorithms.md"
TEMPLATE = Path(__file__).resolve().parent / "template.html"
REPO = "https://github.com/anniketkumar/neural-algorithmic-reasoning"
RAW = "https://raw.githubusercontent.com/anniketkumar/neural-algorithmic-reasoning/main/"


def split_front_matter(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}, text
    return yaml.safe_load(m.group(1)) or {}, text[m.end() :]


def build(out: Path) -> Path:
    meta, body = split_front_matter(POST.read_text(encoding="utf-8"))
    # The page header carries the title and the repository link, so drop them from the body.
    body = re.sub(r"^# .*\n", "", body, count=1, flags=re.M)
    body = re.sub(r"^\*Code, data and every number.*\n", "", body, count=1, flags=re.M)
    body = re.sub(r"<!--.*?-->\n?", "", body, flags=re.S)

    out.mkdir(parents=True, exist_ok=True)
    for rel in sorted(set(re.findall(re.escape(RAW) + r"([\w./-]+\.png)", body))):
        dest = out / "figures" / Path(rel).name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
        body = body.replace(RAW + rel, f"figures/{Path(rel).name}")

    md = markdown.Markdown(extensions=["tables", "toc", "fenced_code", "sane_lists"])
    content = md.convert(body)
    content = re.sub(r"<table>", '<div class="table"><table>', content)
    content = re.sub(r"</table>", "</table></div>", content)
    content = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)" /></p>',
        r'<figure><img src="\2" alt="\1" loading="lazy"><figcaption>\1</figcaption></figure>',
        content,
    )

    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("{{title}}", html.escape(meta.get("title", "Project")))
    page = page.replace("{{description}}", html.escape(meta.get("description", "")))
    page = page.replace("{{repo}}", REPO)
    page = page.replace("{{content}}", content)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").write_text("")
    return out / "index.html"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the project website.")
    ap.add_argument("--out", default="_site")
    print(f"wrote {build(Path(ap.parse_args().out))}")


if __name__ == "__main__":
    main()

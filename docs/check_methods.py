"""Check the built catalogue against the registry, without loading model backends."""

import json
import sys
from pathlib import Path

from docutils.nodes import make_id

import TALENT


def check(site):
    catalogue = (site / "methods.html").read_text(encoding="utf-8")
    pages = {
        TALENT.Architecture.DEEP: "api/methods.html",
        TALENT.Architecture.CLASSICAL: "api/classical_model/index.html",
    }
    html = {page: (site / page).read_text(encoding="utf-8") for page in pages.values()}
    configs = Path(TALENT.__file__).parent / "configs"
    specs = TALENT.list_methods()
    for spec in specs:
        page = pages[spec.architecture]
        anchor = make_id(f"method-{spec.name}")
        if catalogue.count(f'href="{page}#{anchor}"') != 1:
            raise ValueError(f"Missing or duplicate catalogue link for {spec.name}")
        if html[page].count(f'id="{anchor}"') != 1:
            raise ValueError(f"Missing or duplicate adapter entry for {spec.name}")
        for section in ("default", "opt_space"):
            path = configs / section / f"{spec.name}.json"
            if spec.name not in json.loads(path.read_text(encoding="utf-8")):
                raise ValueError(f"Missing {spec.name} in {path}")
            if section == "default" or spec.supports_hpo:
                if f'/configs/{section}/{spec.name}.json"' not in html[page]:
                    raise ValueError(f"Missing {section} link for {spec.name}")
    print(f"Verified catalogue, adapters and configuration files for {len(specs)} methods")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

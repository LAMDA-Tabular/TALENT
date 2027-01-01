"""Render method tables and adapter references without importing model backends."""

from pathlib import Path

from TALENT.model import method_names, method_registry

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/LAMDA-Tabular/TALENT/blob/main/TALENT"


def tasks(spec):
    supported = []
    if spec.supports_classification:
        label = "Classification"
        if spec.max_classes == 2:
            label = "Binary classification"
        elif spec.max_classes is not None:
            label += f" (up to {spec.max_classes} classes)"
        supported.append(label)
    if spec.supports_regression:
        supported.append("Regression")
    return ", ".join(supported)


def budget(spec):
    return f"{spec.train_row_limit:,}" if spec.train_row_limit is not None else "—"


def overview(specs):
    yield f"TALENT registers **{len(specs)} methods**. Select an ID to see its adapter and configuration."
    yield ""
    for family in method_registry.Architecture:
        group = [s for s in specs if s.architecture == family]
        title = "Deep learning" if family == method_registry.Architecture.DEEP else "Classical methods"
        yield f".. list-table:: {title} ({len(group)})"
        yield "   :header-rows: 1"
        yield ""
        yield "   * - Method ID"
        yield "     - Tasks"
        yield "     - HPO"
        yield "     - Training rows"
        for spec in group:
            yield f"   * - :ref:`{spec.name} <method-{spec.name.lower()}>`"
            yield f"     - {tasks(spec)}"
            yield f"     - {'Yes' if spec.supports_hpo else 'No'}"
            yield f"     - {budget(spec)}"
        yield ""


def adapters(specs, family):
    for s in specs:
        if s.architecture != family:
            continue
        module = s.module.removeprefix("TALENT.").replace(".", "/")
        yield f".. _method-{s.name.lower()}:"
        yield ""
        yield f".. rubric:: {method_names.display_name(s.name)} (``{s.name}``)"
        yield ""
        yield f"`{s.class_name} <{REPO}/{module}.py>`__ in ``{s.module}``"
        yield ""
        yield f"* {tasks(s)}. TALENT tuning is {'available' if s.supports_hpo else 'disabled'}."
        if s.supports_classification:
            yield f"* Classification output is ``{s.output_type.value}``."
        if s.train_row_limit is not None:
            yield f"* Default training budget is {budget(s)} rows."
        if s.max_features is not None:
            yield f"* Feature limit is {s.max_features}."
        if s.cat_policy:
            yield "* Allowed ``cat_policy`` values are " + ", ".join(f"``{p}``" for p in s.cat_policy) + "."
        for key in ("normalization", "num_policy"):
            value = getattr(s, key)
            if value is not None:
                yield f"* Requires ``{key}={value}``."
        if s.backend_distribution:
            yield f"* Backend package is ``{s.backend_distribution}``. See :doc:`/dependencies`."
        links = [f"`Default configuration <{REPO}/configs/default/{s.name}.json>`__"]
        if s.supports_hpo:
            links.append(f"`Search space <{REPO}/configs/opt_space/{s.name}.json>`__")
        if family == method_registry.Architecture.CLASSICAL:
            page = s.module.rsplit(".", 1)[-1]
            if (ROOT / "docs/api/classical_model" / f"{page}.rst").exists():
                links.append(f":doc:`Implementation details <{page}>`")
        yield "* " + " · ".join(links)
        yield ""
        for text in (s.notes, s.weights):
            if text:
                # Registry strings are plain text, including version globs and backticks.
                yield text.replace("*", r"\*").replace("`", "``")
                yield ""


def render(app, docname, source):
    if docname not in ("methods", "api/methods", "api/classical_model/index"):
        return
    for path in (__file__, method_names.__file__, method_registry.__file__):
        app.env.note_dependency(path)
    specs = sorted(method_registry.list_methods(), key=lambda s: s.name.casefold())
    if docname == "methods":
        lines = overview(specs)
    else:
        family = (method_registry.Architecture.DEEP if docname == "api/methods"
                  else method_registry.Architecture.CLASSICAL)
        lines = adapters(specs, family)
    source[0] = source[0].replace(".. talent-registry", "\n".join(lines))


def setup(app):
    app.connect("source-read", render)
    return {"parallel_read_safe": True}

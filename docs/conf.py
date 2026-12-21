# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import importlib
import importlib.metadata
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import scallops  # noqa

project = "scallops"
copyright = "2026, Genentech"
author = "SCALLOPS team"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    "nbsphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxarg.ext",
    "sphinx.ext.autosectionlabel",
]

autosectionlabel_prefix_document = True
autosectionlabel_maxdepth = 2

suppress_warnings = [
    "nbsphinx",
]
autodoc_default_options = {"members": True}
autodoc_typehints = "description"
# show "read_image(...)" instead of "scallops.io.read_image(...)" in signatures
add_module_names = False
python_use_unqualified_type_names = True
autosummary_generate = True
todo_include_todos = False
templates_path = ["_templates"]
# outputs.rst and registration_opts.rst are included in command_line.rst
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "outputs.rst",
    "registration_opts.rst",
]

intersphinx_mapping = dict(
    anndata=("https://anndata.readthedocs.io/en/stable/", None),
    dask=("https://docs.dask.org/en/stable/", None),
    distributed=("https://distributed.dask.org/en/stable/", None),
    matplotlib=("https://matplotlib.org/stable/", None),
    numpy=("https://numpy.org/doc/stable/", None),
    pandas=("https://pandas.pydata.org/pandas-docs/stable/", None),
    pytest=("https://docs.pytest.org/en/latest/", None),
    python=("https://docs.python.org/3", None),
    scipy=("https://docs.scipy.org/doc/scipy/", None),
    seaborn=("https://seaborn.pydata.org/", None),
    skimage=("https://scikit-image.org/docs/stable/", None),
    sklearn=("https://scikit-learn.org/stable/", None),
    xarray=("https://docs.xarray.dev/en/stable/", None),
    zarr=("https://zarr.readthedocs.io/en/stable/", None),
)

# strip prompts and console output when copying code blocks
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True
copybutton_line_continuation_character = "\\"


def _github_ref() -> str:
    """Git ref to link source code to: the checked-out commit, else the release tag."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=HERE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        v = importlib.metadata.version("scallops")
    except importlib.metadata.PackageNotFoundError:
        return "main"
    match = re.search(r"\+g([0-9a-f]+)", v)
    if match:
        return match.group(1)
    return "main" if "dev" in v else f"v{v}"


_GITHUB_REF = _github_ref()


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """Link each documented object to its source on GitHub."""
    if domain != "py" or not info["module"]:
        return None
    try:
        obj: Any = importlib.import_module(info["module"])
    except ImportError:
        return None
    for part in info["fullname"].split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    if isinstance(obj, property):
        obj = obj.fget
    try:
        obj = inspect.unwrap(obj)
        source_file = inspect.getsourcefile(obj)
        lines, start = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    if source_file is None:
        return None
    path = os.path.relpath(source_file, HERE.parent)
    if path.startswith(".."):
        return None
    end = start + len(lines) - 1
    return f"https://github.com/Genentech/scallops/blob/{_GITHUB_REF}/{path}#L{start}-L{end}"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_title = "SCALLOPS"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["custom.js"]


def skip_private_members(app, what, name, obj, skip, options):
    if name.startswith("_"):
        return True  # Skip this member
    return skip


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def example_field_to_rubric(app, what, name, obj, options, lines: list[str]) -> None:
    """Render the ``:example:`` (or ``:examples:``) docstring field as a heading.

    Docstrings write the example either indented under ``:example:`` or after it at the
    same indentation. In the second case Sphinx shows an empty "Example" field followed
    by "Return type" before the code, so turn the field into a heading in both cases.
    """
    for i, line in enumerate(lines):
        field = line.strip()
        if field not in (":example:", ":examples:"):
            continue
        base = _indent(line)
        lines[i] = " " * base + ".. rubric:: " + field.strip(":").capitalize()
        # Dedent a block indented under the field to the heading's level.
        end = i + 1
        while end < len(lines) and (
            not lines[end].strip() or _indent(lines[end]) > base
        ):
            end += 1
        block = [line for line in lines[i + 1 : end] if line.strip()]
        if not block:
            continue
        shift = min(_indent(line) for line in block) - base
        for j in range(i + 1, end):
            lines[j] = lines[j][shift:]
        if lines[i + 1].strip():
            lines.insert(i + 1, "")
    # A heading needs a blank line after a preceding field list.
    for i in range(len(lines) - 1, 0, -1):
        if lines[i].lstrip().startswith(".. rubric:: Example") and lines[i - 1].strip():
            lines.insert(i, "")


def setup(app):
    app.connect("autodoc-skip-member", skip_private_members)
    app.connect("autodoc-process-docstring", example_field_to_rubric)


html_logo = "_static/scallopsLogo.png"
html_favicon = "_static/scallopsLogo.png"
html_show_sourcelink = False
html_theme_options = {
    # colors taken from the SCALLOPS logo
    "light_css_variables": {
        "color-brand-primary": "#2f6493",
        "color-brand-content": "#2f6493",
        "color-brand-visited": "#2f6493",
    },
    "dark_css_variables": {
        "color-brand-primary": "#7fb0dc",
        "color-brand-content": "#7fb0dc",
        "color-brand-visited": "#7fb0dc",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/Genentech/scallops",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" '
                'viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 '
                "0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-"
                "1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-"
                ".52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-"
                ".87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-"
                ".36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36."
                "09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 "
                "1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-."
                "01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-"
                '8-8-8z"></path></svg>'
            ),
            "class": "",
        },
    ],
}

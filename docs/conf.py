# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import importlib.metadata
import os
import pathlib
import sys
import warnings

# ---- Project information ----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "HoloGradPy"
copyright = (
    "2026, Paul Schroff, Department of Physics, University of Strathclyde"
)
author = "Paul Schroff"
release = importlib.metadata.version("hologradpy")


paths = [".."]
for path in paths:
    sys.path.insert(0, os.path.abspath(path))

# ---- General configuration --------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "autoapi.extension",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.duration",
    "sphinx.ext.inheritance_diagram",
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "matplotlib.sphinxext.plot_directive",
]

# ---- Code blocks ------------------------------------------------------------
# Strip interpreter and shell prompts when copying, so a copied block runs as
# pasted.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# ---- Inheritance diagrams ---------------------------------------------------
graphviz_output_format = "svg"
inheritance_graph_attrs = {"rankdir": "TB", "size": '""'}
inheritance_node_attrs = {
    "shape": "box",
    "fontsize": 10,
    "height": 0.25,
    "style": "rounded",
}

# ---- Figures ----------------------------------------------------------------
# The scripts in docs/figures draw their figures with matplotlib as the docs
# build. The HTML shows the SVG, and the PDF build includes the PDF copy.
plot_formats = ["svg", "pdf"]
plot_html_show_formats = False
plot_html_show_source_link = False

# The README is included into index.rst below an RST title, so its headings
# start at H2 by design. MyST flags that on any fragment it parses, which is a
# false positive here.
suppress_warnings = ["myst.header"]

# Configuring relative paths for warning messages
_REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _relative_warning(message, category, filename, lineno, line=None):
    path = pathlib.Path(filename)
    try:
        shown = path.resolve().relative_to(_REPOSITORY_ROOT).as_posix()
    except ValueError:
        shown = path.name
    return f"{shown}:{lineno}: {category.__name__}: {message}\n"


warnings.formatwarning = _relative_warning

default_role = "literal"

# ---- Docstrings -------------------------------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_use_rtype = True
napoleon_use_ivar = True

# ---- Type hints -------------------------------------------------------------
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"
autodoc_type_aliases = {}

# ---- AutoAPI ----------------------------------------------------------------
autoapi_dirs = ["../hologradpy"]

# The default drops the __init__ docstring, which is where nearly every
# constructor in this package documents its arguments.
autoapi_python_class_content = "both"

autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_member_order = "groupwise"

# Land on the package page, with its summary tables, in place of the generated
# "API Reference" index: a flat wall of every dotted module path.
autoapi_add_toctree_entry = False

# Keep the generated rst after building
autoapi_keep_files = True


# ---- AutoAPI summaries ------------------------------------------------------
# autoapi fills its summary tables with the first line of a docstring. A
# summary wrapped over lines shows whole: the first paragraph, on one line.
def _first_paragraph(self) -> str:
    lines = []
    for line in self.docstring.splitlines():
        if line.strip():
            lines.append(line.strip())
        elif lines:
            break
    return " ".join(lines)


def setup(app):
    # PythonObject is private to sphinx-autoapi. A release moving it fails
    # this import, and with it the build.
    from autoapi._objects import PythonObject

    PythonObject.summary = property(_first_paragraph)


# ---- Cross-references -------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "slmsuite": ("https://slmsuite.readthedocs.io/en/latest/", None),
    # The example gallery, a Read the Docs subproject. A docstring cites an
    # example by its sphx_glr_ label.
    "examples": (
        "https://hologradpy.readthedocs.io/projects/examples/en/latest/",
        None,
    ),
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# ---- LaTeX ------------------------------------------------------------------
latex_engine = "xelatex"

latex_elements = {
    "extraclassoptions": "openany,oneside",
}

latex_table_style = ["booktabs"]

latex_use_xindy = False

# ---- Options for HTML output ------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_theme_options = {
    "sidebar_hide_name": False,
}

html_static_path = ["_static"]
html_css_files = ["custom.css"]

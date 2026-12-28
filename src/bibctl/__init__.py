"""bibctl: a command-line tool and MCP server for a .bib file and a folder of PDFs."""

__version__ = "0.3.0"


class BibctlError(Exception):
    """A problem to show the user as a plain message, without a traceback."""

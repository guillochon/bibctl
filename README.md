# bibctl

A command-line tool and MCP server for a library made of one `.bib` file and a folder of PDFs.
It lets Claude search, read, add, cite and tidy your papers, and does the same from a terminal.

It is built for libraries created by [BibDesk](https://bibdesk.sourceforge.io/): it reads
BibDesk's PDF links and groups, and rewrites only the fields you change. Everything else in the
file stays as it was, byte for byte. Metadata comes from [SciX](https://scixplorer.org) (ADS),
Crossref and arXiv, so it suits astronomy and physics best.

## Install

You need [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/guillochon/bibctl
cd bibctl
uv sync --extra semantic
uv run bibctl init path/to/library.bib --pdf-dir path/to/pdfs
uv run bibctl index
```

`--extra semantic` adds search by meaning. It is a large download (about 3.5 GB on Windows, with
GPU support). Leave it out for keyword search only.

Connect it to Claude Code, for all your projects:

```sh
claude mcp add --scope user bibctl -- path/to/bibctl/.venv/bin/bibctl mcp
```

On Windows the program is `.venv\Scripts\bibctl.exe`. Close Claude Code before running `uv sync`
there, because Windows won't replace a program that is running.

For SciX, put your [API token](https://scixplorer.org/user/settings/token) in the
`SCIX_API_TOKEN` environment variable or in `~/.config/scix/token`. Without one, bibctl uses
Crossref and arXiv.

## Use

```sh
bibctl search fallback rate of stellar debris      # words, meaning, and text inside PDFs
bibctl search -a rees --from 1985 --to 1995
bibctl read Rees:1988a 1-2
bibctl add 10.1038/s41586-020-2649-2               # or an arXiv ID, bibcode, URL or PDF
bibctl attach Harris:2020a ~/Downloads/paper.pdf   # replaces the arXiv copy
bibctl note Harris:2020a "The NumPy paper"
bibctl summary Harris:2020a                        # its abstract and structured summary
bibctl cites Harris:2020a                          # links to other papers in the library
bibctl graph --update                              # fetch reference lists, show the most cited
bibctl check-tex paper.tex
bibctl export --tex paper.tex -o refs.bib          # without notes, abstracts or PDF links
bibctl doctor                                      # what is wrong with the library
bibctl fix doi                                     # propose fixes, then ask which to apply
bibctl history
bibctl undo
```

Run `bibctl COMMAND --help` for the options.

New papers get keys like `Harris:2020a`, and PDFs names like `Harris2020a-00.pdf`. PDFs are looked
for at the publisher (open downloads only), then SciX, then arXiv.

## Abstracts and summaries

Each entry can hold an `Abstract` and a separate structured `Summary` (question, method, findings,
caveats, useful for), with `Abstract-Source` and `Summary-Source` fields saying where they came
from. Claude fills them in through the MCP tools, following a skill. Install it by copying it:

```sh
mkdir -p ~/.claude/skills
cp -r skills/bibctl-summaries ~/.claude/skills/
```

The skill takes missing abstracts from [Valency](https://valency.io) if you have connected it to
Claude, otherwise from the PDF. It writes summaries from the PDF, when you ask for one, and says
when one is worth offering. Neither text is included when you export a `.bib` for a manuscript.

## Citation graph

`bibctl graph --update` fetches each paper's reference list from SciX, or from Crossref if SciX has
none, and works out which papers in the library cite each other. Later runs only fetch what is
new, and papers you add are linked at once. The graph is kept in `~/.bibctl`, not in the `.bib` file.

## Scanned papers

PDFs without text are read with the OCR your system has: Windows OCR, Apple Vision, or Tesseract
on Linux. [RapidOCR](https://github.com/RapidAI/RapidOCR) reads formulas better, but needs a GPU to
be quick. To use it instead:

```sh
uv sync --extra semantic --extra rapidocr
uv run bibctl index --ocr rapidocr --redo-ocr
```

## Safety

- Every change is backed up first and can be undone, PDFs included.
- Deleted and replaced PDFs move to `.bibctl-trash` in the PDF folder. bibctl never empties it.
- Deleting an entry through Claude takes two calls, with your approval between them.
- The index, backups and settings are in `~/.bibctl`. Your papers are not sent anywhere for
  indexing. Adding papers, fixing
  them and building the citation graph send identifiers and titles to SciX, Crossref and arXiv.
- The lock that keeps two edits apart works on one computer. If you also edit the file elsewhere,
  bibctl notices a change made during its own edit and stops.

BibDesk stores a macOS alias beside each PDF's relative path. bibctl writes only the path. That
BibDesk opens such links has not been tested.

## Development

```sh
uv run pytest
uv run ruff check
```

The design is described in [docs/SPEC.md](docs/SPEC.md).

## License

MIT

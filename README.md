# bibctl

bibctl is a command-line tool and an [MCP](https://modelcontextprotocol.io) server for managing a
library of papers that is stored as one `.bib` file and a folder of PDFs. You can use it from a
terminal, or connect it to an AI agent, which can then search, read, add and cite the papers in your
library. The `bibctl connect` command sets up Claude Code, Codex, Gemini CLI, Antigravity, Grok and
OpenCode, and you can add bibctl by hand to any other agent that supports MCP.

bibctl was written for libraries that were created with [BibDesk](https://bibdesk.sourceforge.io/).
It reads the PDF links and groups that BibDesk stores in the file. When you change a field, bibctl
rewrites only that field and leaves the rest of the file exactly as it was. Metadata for new papers
comes from [SciX](https://scixplorer.org) (formerly ADS), Crossref and arXiv, so coverage is best for
astronomy and physics.

## Installation

On macOS or Linux, run:

```sh
curl -LsSf https://guillochon.github.io/bibctl/install.sh | sh
```

On Windows, run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://guillochon.github.io/bibctl/install.ps1 | iex"
```

The script installs [uv](https://docs.astral.sh/uv/) if you do not already have it, and then uses uv to
install bibctl. To update bibctl, run the same command again. On Windows, first close any agent that
is using bibctl, because Windows does not replace a program while it is running. You can read the
scripts before you run them: [install.sh](https://github.com/guillochon/bibctl/blob/main/docs/install.sh)
and [install.ps1](https://github.com/guillochon/bibctl/blob/main/docs/install.ps1).

The script installs the latest version from GitHub. If you already have uv, you can install the latest
release from [PyPI](https://pypi.org/project/bibctl/) instead:

```sh
uv tool install bibctl
```

After installing, tell bibctl where your library is and build the search index. Indexing a library of a
few thousand PDFs can take several minutes, or longer if many of them are scans.

```sh
bibctl init path/to/library.bib --pdf-dir path/to/pdfs
bibctl index
```

If you have a SciX account, save your [API token](https://scixplorer.org/user/settings/token) in the
`SCIX_API_TOKEN` environment variable or in the file `~/.config/scix/token`. Without a token, bibctl
uses only Crossref and arXiv.

### Semantic search

By default, bibctl searches for the words that you type. It can also find passages that have a similar
meaning but use different words. This uses a small language model that runs on your computer. The model
and the software for it take about 300 MB. To include it, install bibctl with one of these commands and
then run `bibctl index` again:

```sh
curl -LsSf https://guillochon.github.io/bibctl/install.sh | BIBCTL_EXTRAS=semantic sh
```

```powershell
$env:BIBCTL_EXTRAS = 'semantic'; irm https://guillochon.github.io/bibctl/install.ps1 | iex
```

Searching needs no GPU. The first indexing of a large library is slow without one: about 26 passages
per second on the computer we tested, and a paper has about 100. On Windows, bibctl uses any GPU. On
Linux and macOS, it uses the GPU only if you also install PyTorch, as described below.

### Tuning the search to your library

bibctl can train a larger language model further on your own papers, so that it learns the vocabulary of
your field. It starts from Snowflake's `arctic-embed-m-v1.5`, or from the model that you name with
`--start`. This requires PyTorch, which is a download of about 2.5 GB on Windows. PyTorch also makes indexing
several times faster on an NVIDIA GPU. To include it, set `BIBCTL_EXTRAS` to `semantic,tune`, run the
installation command again, and then run:

```sh
bibctl tune
```

Tuning needs at least 300 papers that have both an abstract and a readable PDF, and in practice a GPU with
about 4 GB of free memory. bibctl keeps some of your papers out of the training and uses them to compare
the new model with the current one. It keeps the new model only if it is clearly better, and asks before
it switches to it. After a switch, it embeds all passages again. To go back, run
`bibctl tune --use BAAI/bge-small-en-v1.5`.

The installation scripts choose the PyTorch build that suits your GPU. If you install
`bibctl[semantic,tune]` from PyPI yourself, set the environment variable `UV_TORCH_BACKEND` to `auto`
first. Otherwise, on Windows you get a build that does not use the GPU.

## Connecting an agent

Run `bibctl connect` to list the supported agents that are installed on your computer, and then name
the ones that you want to connect:

```sh
bibctl connect
bibctl connect claude codex
```

| Agent | Name | Skill goes to |
|---|---|---|
| Claude Code | `claude` | `~/.claude/skills` |
| Codex | `codex` | `~/.agents/skills` |
| Gemini CLI | `gemini` | `~/.agents/skills` |
| Antigravity | `antigravity` | `~/.agents/skills` |
| Grok | `grok` | `~/.agents/skills` |
| OpenCode | `opencode` | `~/.agents/skills` |

For each agent, bibctl runs the agent's own `mcp add` command, so that the server is available in all
of your projects. It also installs a [skill](https://github.com/guillochon/bibctl/blob/main/skills/bibctl-summaries/SKILL.md), which is a set of
instructions that the agent follows when it writes abstracts and summaries. Use `--no-skill` if you do
not want the skill. The agent will see bibctl the next time that you start a session.

To connect an agent that is not in the table, add a local (stdio) MCP server that runs the command
`bibctl mcp`. Many agents accept a configuration like this one:

```json
{ "mcpServers": { "bibctl": { "command": "bibctl", "args": ["mcp"] } } }
```

If the agent cannot find `bibctl`, use the full path that `bibctl connect` prints. If the agent supports
skills, `bibctl connect --skill FOLDER` copies the skill into a folder that you choose. An agent that
does not support MCP can still run the commands in the next section, and `bibctl --json COMMAND` prints
the results as JSON.

## Commands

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

Run `bibctl COMMAND --help` to see the options for a command.

bibctl gives new papers keys like `Harris:2020a` and names their PDFs like `Harris2020a-00.pdf`. To find
a PDF, it tries the publisher first (open-access copies only), then SciX, then arXiv.

## Abstracts and summaries

Each entry can have an `Abstract` field and a `Summary` field. The abstract is the one that the authors
wrote. The summary is written by an agent after it reads the paper, and has five parts: the question,
the method, the findings, the caveats, and what the paper is useful for. The `Abstract-Source` and
`Summary-Source` fields record where each text came from.

When you ask an agent to fill in a missing abstract, it looks the paper up in
[Valency](https://valency.io) if you have connected Valency to the agent, and otherwise copies the
abstract from the PDF. If the paper has no abstract, the agent writes a short one from the text of the
paper, and the source field says so. An agent may suggest a summary, but it writes one only when you ask.
Abstracts and summaries are left out when you export a `.bib` file for a manuscript.

## Citation graph

`bibctl graph --update` downloads the reference list of each paper from SciX, or from Crossref if SciX
does not have one, and finds which papers in your library cite each other. After the first run, it
downloads only the lists that are missing. When you add a paper, bibctl also finds its links to the rest
of the library. The graph is stored in `~/.bibctl` and not in the `.bib` file.

## Scanned papers

If a PDF contains no text, bibctl reads it with the OCR software that is part of your system: Windows
OCR, Apple Vision, or Tesseract on Linux. [RapidOCR](https://github.com/RapidAI/RapidOCR) is better at
reading formulas, and it also reads printed Chinese, Japanese, Korean, Arabic, Persian and Thai. It picks
the language by itself, and downloads the Arabic, Korean and Thai models (8 to 14 MB each) when a scan
needs them. It is slow without a GPU. To use it, set `BIBCTL_EXTRAS` to `rapidocr` (or to
`semantic,rapidocr`), run the installation command again, and then run:

```sh
bibctl index --ocr rapidocr --redo-ocr
```

Some scans come with text from another program, and that text can be garbled, above all in old books and
in scripts other than Latin. bibctl cannot tell and does not read such a PDF again by itself. To read all
PDFs of a paper again, give its key:

```sh
bibctl index --ocr rapidocr --force-ocr Huang:1600a
```

## Backups and privacy

- bibctl records every change so that you can undo it, including changes to PDFs. If you have changed
  the same entry again since, undo the later change first.
- When you delete or replace a PDF, bibctl moves the old file to the folder `.bibctl-trash` inside your
  PDF folder. It never empties this folder.
- When an agent deletes an entry, it first has to show you what would be deleted and ask for your
  approval. The deletion then takes a second call.
- The index, the backups and the settings are stored in `~/.bibctl` on your computer. bibctl does not
  upload your papers. It sends identifiers and titles to SciX, Crossref and arXiv when you add papers,
  fix entries or build the citation graph. If you use an agent, the text that it reads is sent to the
  company that runs its model.
- If two programs on the same computer use bibctl at once, a lock prevents them from editing the file at
  the same time. The lock does not work across computers. If the file changes while bibctl is editing
  it, bibctl stops without saving.

BibDesk stores two references to each PDF: a relative path and a macOS alias. bibctl writes only the
path. We have not tested whether BibDesk opens links that bibctl has written.

## Development

```sh
git clone https://github.com/guillochon/bibctl
cd bibctl
uv sync --extra semantic --extra tune
uv run pytest
uv run ruff check
```

[docs/SPEC.md](https://github.com/guillochon/bibctl/blob/main/docs/SPEC.md) describes the design.

To release a version, change it in `pyproject.toml` and `src/bibctl/__init__.py`, run `uv lock`, commit,
and push a tag such as `v0.1.0`. GitHub Actions then tests the package and publishes it to PyPI.

## License

MIT

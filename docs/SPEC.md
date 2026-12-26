# bibctl specification

Status: agreed in interview on 2026-12-25 and implemented as version 0.1.0.

bibctl is a command-line tool and MCP server for a reference library made of one
`.bib` file and a folder of PDFs. It lets AI agents find, read, add, cite and tidy papers.
It is built for libraries created by BibDesk and keeps them readable by BibDesk.

## Decisions

| Topic | Decision |
|---|---|
| Source of truth | The `.bib` file. bibctl owns it and edits it in place. |
| Uses | Find and read, add papers, cite while writing, clean up and organize. |
| PDF search | Keyword index plus search by meaning, both local. |
| Scanned PDFs | Read with the operating system's OCR. RapidOCR is an optional extra that bibctl suggests. |
| Writes from agents | Applied at once, with a backup and undo. Deletes need confirmation. |
| PDF source order | Published version, then SciX, then arXiv. |
| Paywalled journal PDF | File the next available copy, mark it as not published, allow a later swap. |
| Cite keys | `Author:YYYYa`, next free letter. Existing keys are never renamed. |
| Notes | In the entry's `Annote` field. |
| Abstracts | In `Abstract`, from Valency when it has one, otherwise from the PDF. |
| Summaries | In `Summary`, under fixed headings, written on demand. A skill says when it makes sense. |
| Citation graph | In a local database, not in the `.bib` file. |
| Problems in old entries | Reported, then fixed in approved, undoable batches. |
| Client | Any agent that speaks MCP over stdio. No remote server. |
| Distribution | Public GitHub repo, MIT license. |

## The library file

- Only the entries being changed are rewritten. Every other byte stays as it was,
  including `@comment` blocks (BibDesk static and smart groups), field order and
  string encoding.
- PDF links live in `Bdsk-File-N` fields: base64 binary property lists holding a
  relative path and a macOS alias. bibctl reads the relative path. New links are
  written in the same format without the alias. Whether BibDesk accepts a link with
  no alias is untested.
- A `.bib` file may contain the same key twice for different papers. bibctl must load
  such a file, report it, and refuse to edit by that key until it is resolved. Resolving
  it is the one case where bibctl may offer to rename a key.
- PDFs are named `AuthorYYYYa-00.pdf`, counting up for further files.

### Write safety

1. Take a lock on this computer, then read the file afresh and make the edit on that copy, so
   changes made since the caller last looked are kept.
2. Save a backup of the file and a journal record of the operation on the local disk.
3. Write a temporary file beside the original, check that it reads back and parses, check that
   the original has not changed meanwhile, then replace it.

An operation cut short by a crash is settled at the start of the next one.

`undo` reverses the last operation, or a whole batch, including any PDF that was filed.
Removed or replaced PDFs go to a trash folder managed by bibctl, not permanent deletion.
Deleting is two calls: the first describes what would go and returns a token, the second
passes the token back. An undo works out of order as long as what it changed was not edited
again since.

## Search

- A local database (SQLite with FTS5) holds metadata, abstracts, notes and
  PDF text by page. It can be rebuilt from the library at any time and never holds
  anything that exists nowhere else.
- Search by meaning uses embeddings from a local model, on the GPU when there is one and
  the CPU otherwise. No paper text leaves the machine for indexing. The model is
  configurable. The default, `BAAI/bge-small-en-v1.5`, was compared with three others on 502
  papers from a real astronomy library: given one sentence of an abstract, find the paper from
  its body text alone.

  | Model | Right paper first | In the top 5 | Relative speed |
  |---|---|---|---|
  | all-MiniLM-L6-v2 | 46% | 71% | 3.2 |
  | **bge-small-en-v1.5** | 54% | 78% | 1 |
  | bge-base-en-v1.5 | 57% | 79% | 0.37 |
  | gte-modernbert-base | 59% | 80% | 0.12 |

  Speeds were measured on a GPU shared with other jobs, so they are rough.
- ONNX Runtime runs the model, so a model must publish an ONNX version and use its first token or the
  average as the embedding. If PyTorch is installed, bibctl indexes with it instead, through its own
  small BERT module. Passages per second on an RTX 3080 with bge-small: PyTorch 519, ONNX Runtime
  with DirectML 149, and 26 on the CPU. The vectors are the same.
- The vectors are kept in half precision in memory and widened a few at a time during a search. With 768
  numbers for each of 273,000 passages, that takes 420 MB instead of 840 and adds 0.4 seconds.
- `tune` trains a BERT model further on the library. Pairs are a sentence of an abstract, or a title,
  and one of the three passages of that paper most similar to it. The wrong answers are the other
  passages in the batch, and for each question two similar passages from other papers. Passages that
  repeat the abstract are left out.
  - Each batch is worked out a few texts at a time, so that the default model fits in about 4 GB.
  - The papers used for the comparison are picked by a hash of the cite key, so a later tuning never
    trains on them.
  - A model is kept only if the 95% interval of its gain in mean reciprocal rank is above zero.
  - The new weights are written into copies of the published files, which needs no export software.
    The result is checked before it is kept.
  - Tuning starts from snowflake-arctic-embed-m-v1.5, the best of 15 published models on one real
    library, three of them from NASA. Tuned on 1895 papers and compared on 332 others, it put the
    right paper first for 80% of questions, and a tuned bge-small did for 74%. In the top 5 it was 94%
    and 91%. It took 12 minutes on an RTX 3080. These percentages can't be compared with the table
    above, which used other papers.
  - Bigger batches, a second pass, a higher learning rate and more wrong answers made no clear
    difference.
  - Tuning helps with questions worded like an abstract. On 48 questions in everyday words about the
    same papers, tuned and untuned arctic-embed-m-v1.5 both put the right paper first for 52%, and the
    tuned bge-small for 44%. With so few questions, none of these differences is certain.
  - bge-small stays the default for indexing, because it is about three times as fast without a GPU.
- Results merge both rankings, and give cite key, title, page and a snippet.
- Indexing is incremental by file size and modification time, can be resumed, and runs at
  below-normal CPU priority.
- PDFs with no text layer are read with OCR: Windows OCR, Apple Vision, or Tesseract on Linux,
  whichever the system has. RapidOCR can be installed as an extra. It reads formulas better but
  needs a GPU to be quick. Text from OCR is labelled as such when it is read. Text repeated on most
  pages, such as the bibcode SciX stamps on its scans, does not count as a text layer.
- RapidOCR reads pages of several files together: other processes draw them, the GPU reads lines in
  batches, and two operators added to the model let the GPU pick each character. RapidOCR alone passes
  18,700 scores for each place in a line to the CPU. On an RTX 3080 with DirectML a page takes 0.07 to 0.19
  seconds instead of 1.1.
  - Batches and pages come in a few fixed sizes, each with its own session. With changing sizes DirectML is
    several times slower, and it keeps memory for every size until the GPU is full.
  - Only one thread uses the GPU at a time, because DirectML fails otherwise.
  - The usual model reads Latin, Greek, Chinese and Japanese. If it is unsure about lines from the middle
    of a file, the Arabic, Korean and Thai models are tried. If none reads them well, as with handwriting, the file
    keeps the text it had.
  - The Korean model leaves out Chinese characters. In Korean papers the usual model therefore reads each
    line too, and its reading is used for lines without Korean. Chinese words inside Korean lines are lost.
  - Lines are not checked for being upside down, because upright lines were turned by mistake.
- The library may be on a slow network drive: searches must use only the local index, and
  must work when the drive is offline.
- The converted library is kept in `library.pickle`, so that a command need not parse the .bib file
  again. It is used only if the .bib file and bibctl's own code are unchanged. If only the .bib file
  changed, entries that are the same are reused. It can be deleted at any time.

## Abstracts and summaries

- `Abstract` is the paper's own text. `Abstract-Source` records whether it came from Valency, was
  copied from the PDF, or was written from a paper that prints none.
- `Summary` holds five parts, one per line: Question, Method, Findings, Caveats, Useful for.
  `Summary-Source` records whether it was based on the PDF or only the abstract, and the date.
- bibctl only stores them. The agent writes them, following `skills/bibctl-summaries`. Valency is
  an MCP server connected to the agent, so the skill uses it and bibctl does not.
- Neither is overwritten unless asked. Summaries are searchable, and both are left out of exports.
- Other sources of summaries were tried on 2026-12-25 with papers from a real astronomy library.
  alphaXiv had a report for 1 of 14, and Semantic Scholar a one-sentence summary for 25 of 300, at
  least one of them about another paper. Neither is used.

## Citation graph

- Reference lists come from SciX, then Crossref, and are stored whole in `citations.sqlite`. A
  paper added later is therefore linked to those already citing it without fetching them again.
- Papers are matched by DOI, arXiv ID and every bibcode SciX lists, so a new cite key or a
  preprint that gets published keeps its links. A paper found by identifier must also match on title,
  or on arXiv ID and first author.
- "Cites nothing here" and "no reference list known" are told apart.
- Papers without a reference list are asked about again after 30 days.

## Adding a paper

Input is a DOI, arXiv ID, ADS/SciX bibcode, URL or local PDF.

1. Resolve identifiers and look for an existing entry by DOI, arXiv ID, bibcode, then
   title. A match is reported, not added twice.
2. Fetch metadata from SciX, falling back to Crossref and arXiv.
3. Assign the key and write the entry.
4. Try for a PDF in order: publisher (open downloads only), SciX, arXiv. Check that the
   download is really a PDF. bibctl does not bypass paywalls or bot checks.
5. Record where the PDF came from in the `Pdf-Source` field. If none was found, keep the entry and flag it.

`attach` files a PDF you downloaded yourself, replacing a preprint copy if there is one.

### SciX token

Read from, in order: `SCIX_API_TOKEN`, `ADS_API_TOKEN`, `ADS_DEV_KEY`, `ADS_TOKEN`, then
the files `~/.config/scix/token` and `~/.ads/dev_key`. The token is never logged, returned by a
tool or written to the config. Without one, SciX steps are skipped with a clear message.

## Commands and tools

Both interfaces call the same core, so they behave the same way.

| CLI | MCP tool | Purpose |
|---|---|---|
| `search` | `search` | Metadata, keyword and meaning search, with filters |
| `show` | `get_entry` | One entry: metadata, files, notes, groups |
| `read` | `read_pdf` | Text of chosen pages, with page numbers |
| `open` | none | Open the PDF in the default viewer |
| `add` | `add_paper` | Add from an identifier or PDF |
| `attach` | `attach_pdf` | File or replace a PDF |
| `edit` | `edit_entry` | Change fields |
| `note` | `add_note` | Append to `Annote` |
| `summary` | `get_summary`, `set_summary`, `set_abstract`, `list_missing` | Abstracts and summaries |
| `cites` | `get_citations` | What a paper cites in the library, and what cites it |
| `graph` | `citation_graph`, `update_citations` | Links among papers; fetch reference lists |
| `group` | `list_groups`, `edit_group` | List and edit static groups |
| `rm` | `delete_entry` | Two-step delete |
| `export` | `export_bib` | Write a `.bib` subset by keys or from a `.tex` file |
| `check-tex` | `check_tex` | Citations in a manuscript that the library lacks |
| `doctor` | `check_library` | Report problems |
| `fix` | `propose_fixes`, `apply_fixes` | Propose a batch of fixes, apply the approved ones |
| `history` | `history` | Recent operations |
| `undo` | `undo` | Reverse an operation or batch |
| `index` | `index_status` | Build or update the index; the tool only reports |
| `tune` | none | Fine-tune the model for search by meaning |
| `init` | none | Choose the library |
| `mcp` | none | Run the MCP server |

`export` leaves out `Bdsk-*` fields, abstracts, summaries and notes, so private notes do not end up in
a manuscript's repository.

`doctor` reports: repeated keys, likely duplicate papers, entries with no PDF, PDFs no
entry links to, broken links, missing DOIs or abstracts, misspelled field names, and
preprint records whose paper has since been published.

## Implementation

- Python 3.12 or later, managed with uv, using the official MCP Python SDK.
- PDF text through pypdfium2, whose license is compatible with MIT. PyMuPDF is AGPL and
  is not used.
- Dependencies are kept few. Search by meaning is an optional extra without PyTorch, and PyTorch is
  a second one, for tuning and faster indexing.
- Settings, index, backups and history live in `~/.bibctl`, not in AppData: packaged Windows
  apps get a private copy of AppData, so the server and the command line would disagree. No personal
  paths, library data, PDFs or tokens in the repository; tests use a small made-up library.

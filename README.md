# Academic workspace

Tools for turning course and research material into searchable Markdown, and for studying and researching with it. Most of them are Python command-line programs that use Google's Gemini models, and some also use local models or a cloud GPU.

This repository holds the code, documentation and a small synthetic example. It doesn't include course materials, research notes or a populated library. You add your own files.

## What it can do

**Convert documents to Markdown**
- Transcribe lecture notes, problem sets, exams and handwritten scans.
- Convert textbooks (needs a paid Google Cloud GPU), journal-article PDFs and `.docx` essays.
- Turn YouTube lectures into notes.

**Search and study**
- Build a tagged, passage-level index across your files and search it.
- Ask a tutoring agent questions answered from your own material, or run a guided Socratic session on a problem set.
- Draft study guides, improve summaries, generate practice problems, and build interactive visualisations and concept graphs.
- Make MP3 narration of notes for listening.

**Research**
- Find journal articles by author or topic and collect the ones that are openly available.
- Extract findings from a research corpus for your review.
- Check that citations name the works they link to.

**Related tools**
- A resume manager that keeps a structured master resume and tailors it to a role.
- Scripts that check the library for inconsistencies.

These vary in maturity, and several need extra software or setup. The [package guide](ai-sandbox/academic-rag-model/README.md) lists each one with its requirements. The setup and example below cover one path only: transcribe a PDF, index it and search it.

## Requirements

- **Git 2.31 or newer** (check with `git --version`).
- **Python 3.13** (check with `python --version`).
- **A Gemini API key** with access to Gemini 3.1 Flash-Lite and Gemini Embedding 001. A free key from [Google AI Studio](https://aistudio.google.com/apikey) works for the example, but free keys can be refused with a "503 high demand" message at busy times (see [Troubleshooting](#troubleshooting)). Gemini requests may incur usage charges on a paid key.

The walkthrough uses the included synthetic garden-design PDF.

## Setup

These steps assume you have not used Git before. Run each command in a terminal (PowerShell on Windows).

1. Download ("clone") the repository into an empty folder and move into it:

```sh
git clone https://github.com/AaronScherf/academic-workspace.git
cd academic-workspace
```

2. Move into the Python project and create a virtual environment, a private folder that keeps this project's Python packages separate from the rest of your computer:

```sh
cd ai-sandbox/academic-rag-model
python -m venv .venv
```

If you have several Python versions installed, `python` may not be 3.13. On Windows, create the environment with the launcher instead: `py -3.13 -m venv .venv`.

3. Activate the virtual environment. Run **one** of the following two commands, whichever matches your computer, not both.

On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```sh
source .venv/bin/activate
```

Your prompt should now start with `(.venv)`. If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and repeat the activation.

4. Install the packages and set up the workspace:

```sh
python -m pip install -r requirements-working-path.txt
python -m tools.setup_workspace
```

Setup copies the example inputs, creates `ai-sandbox/.env` from its template, and configures the Git hooks (private data folders are ignored, and the pre-commit and pre-push hooks refuse their contents).

5. Add your Gemini key. Open `ai-sandbox/.env` in a text editor (on Windows: `notepad ..\.env`) and paste your key after `GEMINI_API_KEY=`, with no spaces or quotes. That is the only line the example needs. Everything else in the file is optional and commented out; the file says what each optional setting is for.

## Working example

From `ai-sandbox/academic-rag-model` (where you already are):

```sh
python -m pipelines.transcribe_notes.transcribe_notes --notes-subdir academic_resources/garden_design/lecture_notes --driver api --force-vision --model gemini-3.1-flash-lite
python -m core.indexer.index_search chunk --course garden_design
python -m core.indexer.index_search query "how deep should a raised bed be" --passages
```

Compare your results with the [saved transcription](examples/saved_outputs/working_path/raised_beds.md) and [saved search results](examples/saved_outputs/working_path/search_results.txt). Those files are in the repository's top-level `examples/saved_outputs/working_path/` folder, two levels up from where you are now (`..\..\examples\saved_outputs\working_path\`). The search scores are close to the saved ones but not identical, and the transcription wording varies from run to run.

A message that mentions `AFC` (automatic function calling) comes from Google's Python library. It did not affect the example's results in our trials, and you can ignore it.

## Troubleshooting

- **`503 UNAVAILABLE ... high demand` from Gemini.** Google is temporarily refusing requests, which happens more often on free keys. Wait a few minutes and run the command again. If it happened while transcribing, the file is written but its search index card is missing; create the card, then repeat the `chunk` step:

```sh
python -m core.indexer.index_search rebuild --course garden_design
```

`rebuild` may report `updated: 1` even when that card failed again with another 503. If `chunk` or the search then finds nothing, wait a few minutes and run `rebuild` once more.

## Project templates

The examples provide an [evidence synthesis template](examples/research/independent-research/projects/templates/evidence/README.md) and a [study template](examples/research/independent-research/projects/templates/study/README.md).

## License

The repository code is available under the [MIT License](LICENSE). See the [dependency licenses](ai-sandbox/academic-rag-model/README.md#dependency-licences) for third-party terms.

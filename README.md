# Academic RAG workspace

Convert PDFs and documents into Markdown, build a searchable passage index, and use that index for grounded question answering and study tools. See the [package guide](ai-sandbox/academic-rag-model/README.md) for individual workflows.

## Requirements

Use Git, Python 3.13, and a Gemini API key with access to Gemini 3.1 Flash-Lite and Gemini Embedding 001 for the example. Gemini requests may incur usage charges. The free tier has not been tried. The walkthrough uses the included synthetic garden-design PDF.

## Setup

From the primary checkout, change to the Python project and create a virtual environment:

```sh
cd ai-sandbox/academic-rag-model
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in PowerShell. Then run:

```sh
python -m pip install -r requirements-working-path.txt
python -m tools.setup_workspace
```

Setup copies missing example inputs and creates `ai-sandbox/.env` from its template at the repository root level. Set `GEMINI_API_KEY` in that file before running the example. The default setup configures the Git hooks. Private data folders are ignored, and the pre-commit and pre-push hooks refuse their contents.

## Working example

From `ai-sandbox/academic-rag-model`:

```sh
python -m pipelines.transcribe_notes.transcribe_notes --notes-subdir academic_resources/garden_design/lecture_notes --driver api --force-vision --model gemini-3.1-flash-lite
python -m core.indexer.index_search chunk --course garden_design
python -m core.indexer.index_search query "how deep should a raised bed be" --passages
```

Compare your results with the [saved transcription](examples/saved_outputs/working_path/raised_beds.md) and [saved search results](examples/saved_outputs/working_path/search_results.txt).

## Project templates

The examples provide an [evidence synthesis template](examples/research/independent-research/projects/templates/evidence/README.md) and a [study template](examples/research/independent-research/projects/templates/study/README.md).

## License

The repository code is available under the [MIT License](LICENSE). See the [dependency licenses](ai-sandbox/academic-rag-model/README.md#dependency-licences) for third-party terms.

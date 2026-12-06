# Notes postprocessing

This command checks Markdown produced by the [notes transcription pipeline](../transcribe_notes/README.md). It finds likely errors on locally transcribed pages, then uses the original PDF page image to verify and correct flagged text.

## Status

2026-12-01. The standalone CLI is implemented. It handles every page in local transcripts and only unrepaired pages in hybrid transcripts. It skips documents marked `postprocessed: true` unless you pass `--reprocess`. Corpus-health apply integration is pending. Coordinate with other writers and Obsidian sync before running against a shared vault. Live academic-hub runs take local corpus locks.

## Requirements

- **Python packages** — PyMuPDF, PyYAML, PyTorch, transformers and google-genai.
- **Local software** — Git for corpus locks.
- **Models** — GPT-2, DistilBERT and Gemini for live verification.
- **Accounts and keys** — Gemini key for live verification.
- **Costs** — Gemini usage for live verification.
- **Input data** — Page-marked Markdown transcripts and corresponding PDFs.
- **Cloud resources** — None beyond the APIs described above.

- Python 3.13+, PyYAML for frontmatter, PyMuPDF for PDF text and rendering, and PyTorch and Hugging Face `transformers` for CPU scoring. Install the project requirements and ensure CPU PyTorch is installed in the same environment. Git is needed for writes that use academic-hub corpus locks.
- Hugging Face model and tokenizer files for `gpt2` and `distilbert-base-cased`. Allow downloads on first use or populate the local cache ahead of time. GPT-2 narrows the candidates and DistilBERT scores suspicious spans.
- For a live run, install `google-genai` and set `GEMINI_API_KEY` in the environment or in the sibling `ai-sandbox/.env` loaded with `python-dotenv`. The key must have access to `gemini-3.1-flash-lite`. A dry run uses local scoring and needs no Gemini key.
- Input Markdown in a `processed_outputs/` directory, with transcription frontmatter containing `routing`, `total_pages`, and `source_pdf`, plus the `<!-- page N -->` markers. For hybrid transcripts, `repaired_pages` identifies pages already repaired. Place the named PDF in the parent of `processed_outputs/`. Missing PDFs make eligible pages unverifiable.

Local scoring has no API cost. Live verification sends the source image and a text hint to Gemini for each flagged page. Cost depends on the number of flagged pages, model usage and retries. Use a dry run to estimate the number of pages before making Gemini requests.

## Run

From `academic-rag-model/`, preview the candidates in a copy of your inputs.

```powershell
python -m pipelines.postprocess_notes.postprocess_notes --root "C:/path/to/notes-copy" --dry-run
```

Remove `--dry-run` to verify flagged pages and apply corrections. Repeat `--root` for multiple source trees, or pass `--file "example.md"` to restrict the targets. A live run can rewrite the selected Markdown, set `postprocessed: true`, and write a sibling `*_postprocess_log.json`. It reports repeated unresolved findings for manual review.

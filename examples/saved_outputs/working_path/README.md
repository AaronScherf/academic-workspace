# Saved working-path outputs

Generated on 2026-12-01 from a scratch copy of the example academic hub.
Gemini 3.1 Flash-Lite transcribed the PDF and generated its index card.
Gemini Embedding 001 embedded the indexed material and search query.

From `ai-sandbox/academic-rag-model` after setup, run:

```sh
python -m pipelines.transcribe_notes.transcribe_notes --notes-subdir academic_resources/garden_design/lecture_notes --driver api --force-vision --model gemini-3.1-flash-lite
python -m core.indexer.index_search chunk --course garden_design
python -m core.indexer.index_search query "how deep should a raised bed be" --passages
```

For this run, the hub override and the two index commands' `--root` options
pointed to the scratch hub. The saved search output displays that root as
`academic-hub`.

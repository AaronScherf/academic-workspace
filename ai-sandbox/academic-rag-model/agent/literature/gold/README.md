# Gold set

The bundled `gold_set.example.yaml` is an invented two-paper format reference.
Each entry pairs a record's file ID with expected facet values.

Run `python -m agent.literature eval --gold PATH` to score your own evaluation set.
Without `--gold`, the command reads `gold_set.yaml` in this directory and reports
its path if the file is missing.
The command reports aggregate facet precision and recall, proposals per record,
card bounce rate, and double-pass agreement. Keep evaluation sets derived from
private corpora outside the public checkout.

The default `gold_set.yaml` is private and excluded from publication. See [the example gold set](gold_set.example.yaml) for the format.

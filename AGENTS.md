# ahocorasick-ner

Dictionary NER with the Aho-Corasick algorithm: three backends, dataset loaders and an OVOS intent transformer.

## Map

| Path | Content |
| :--- | :--- |
| `ahocorasick_ner/__init__.py` | `AhocorasickNER`. |
| `ahocorasick_ner/automaton.py` | Automaton builder for the NumPy and ONNX backends. |
| `ahocorasick_ner/numpy_backend.py`, `onnx_backend.py` | The other two backends. |
| `ahocorasick_ner/datasets.py` | Loader classes. |
| `ahocorasick_ner/opm.py` | `AhocorasickNERTransformer`. |
| `examples/` | Runnable scripts and the benchmark. |
| `test/unittests/` | Pytest tests. |

## Setup and test

```bash
uv venv
uv pip install --prerelease=allow -e ".[test,opm]"
.venv/bin/pytest
```

## Rules

- Branch from `dev` and open the pull request against `dev`.
- Do not edit `ahocorasick_ner/version.py` or `CHANGELOG.md`.
- The three backends have the same API. Change them together.
- Each `python` block in the docs that a `text` block follows is run by the `verify` command of its page.
  The command of `docs/datasets.md` downloads data, so it needs network access and the `datasets` extra.

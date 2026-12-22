# Backends

<!-- agent-hint
covers: which backend to use and how the three differ
source: ahocorasick_ner/numpy_backend.py, ahocorasick_ner/onnx_backend.py, ahocorasick_ner/automaton.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/backends.md
see: datasets.md
-->

This page compares the three tagger classes. All three have `add_word`, `fit`, `tag`, `save` and `load`.

## Example

```bash
uv pip install --prerelease=allow "ahocorasick-ner[numpy,onnx]"
```

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from ahocorasick_ner.numpy_backend import NumpyAhocorasickNER
from ahocorasick_ner.onnx_backend import OnnxAhocorasickNER

with TemporaryDirectory() as folder:
    for cls in (NumpyAhocorasickNER, OnnxAhocorasickNER):
        ner = cls()
        ner.add_word("city", "Tokyo")
        ner.save(str(Path(folder) / cls.__name__))

        loaded = cls()
        loaded.load(str(Path(folder) / cls.__name__))
        print(cls.__name__, list(loaded.tag("fly to Tokyo")))
    print(*sorted(p.name for p in Path(folder).iterdir()), sep="\n")
```

```text
NumpyAhocorasickNER [{'start': 7, 'end': 11, 'word': 'Tokyo', 'label': 'city'}]
OnnxAhocorasickNER [{'start': 7, 'end': 11, 'word': 'Tokyo', 'label': 'city'}]
NumpyAhocorasickNER.npz
OnnxAhocorasickNER.npz
OnnxAhocorasickNER.onnx
```

## Comparison

| Class | Module | Extra | Saved files |
| :--- | :--- | :--- | :--- |
| `AhocorasickNER` | `ahocorasick_ner` | none | One pickle file. |
| `NumpyAhocorasickNER` | `ahocorasick_ner.numpy_backend` | `numpy` | `<path>.npz` |
| `OnnxAhocorasickNER` | `ahocorasick_ner.onnx_backend` | `onnx` | `<path>.onnx` and `<path>.npz` |

- `AhocorasickNER` uses the C extension `pyahocorasick`. It is the default.
- `NumpyAhocorasickNER` builds the automaton in Python and keeps it as NumPy arrays.
  The import of its module also loads `ahocorasick_ner`, so `pyahocorasick` must be installed.
- `OnnxAhocorasickNER` runs the state transitions in `onnxruntime`. The word boundary and overlap steps run in Python.

The NumPy and ONNX classes differ from the default class in these points:

- With one text under two labels, they keep the first label, not the last one.
- They store `case_sensitive` in the file.
- `save` calls `fit` first.
- A tagger with no entry returns no match and raises no error.

`load` reads the `.npz` file without pickle. If that fails, it reads the file with pickle, so load only files that you trust.

---
[← Tag text](usage.md) · [Home](index.md) · [Datasets →](datasets.md)

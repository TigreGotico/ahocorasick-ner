# ahocorasick-ner

<!-- agent-hint
covers: what the library does, how to install it and a first run
source: ahocorasick_ner/__init__.py, pyproject.toml
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' README.md
see: docs/index.md
-->

ahocorasick-ner finds the words and phrases of your own lists in a text, and gives each one a label.
It uses the [Aho-Corasick algorithm](https://doi.org/10.1145/360825.360855), so one pass over the text checks all the entries.
It needs no training data and no model.

## Install

```bash
uv pip install --prerelease=allow ahocorasick-ner
```

## Quickstart

```python
from ahocorasick_ner import AhocorasickNER

ner = AhocorasickNER()
ner.add_word("city", "New York")
ner.add_word("city", "London")
ner.add_word("country", "Japan")
ner.fit()

for entity in ner.tag("I flew from New York to London, then on to Japan."):
    print(entity)
```

```text
{'start': 12, 'end': 19, 'word': 'New York', 'label': 'city'}
{'start': 24, 'end': 29, 'word': 'London', 'label': 'city'}
{'start': 43, 'end': 47, 'word': 'Japan', 'label': 'country'}
```

`end` is the index of the last character. `tag` skips entries shorter than 5 characters unless you set `min_word_len`.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Tag text](docs/usage.md) | The methods, the matching rules, save and load, and the limits. |
| [Backends](docs/backends.md) | The C, NumPy and ONNX classes and how they differ. |
| [Datasets](docs/datasets.md) | The loaders that fill a tagger from Hugging Face datasets. |
| [OVOS plugin](docs/opm.md) | The intent transformer for OpenVoiceOS. |

## License

[Apache-2.0](LICENSE).

## References

Aho, A. V. and Corasick, M. J. (1975). Efficient string matching: an aid to bibliographic search.
*Communications of the ACM* 18(6). [doi:10.1145/360825.360855](https://doi.org/10.1145/360825.360855)

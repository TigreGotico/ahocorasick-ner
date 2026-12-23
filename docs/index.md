# ahocorasick-ner documentation

<!-- agent-hint
covers: a first run, the reading order of the docs and one line for each page
source: docs/
generated: no
verify: diff <(ls docs/*.md | grep -v index.md | xargs -n1 basename | sort) <(grep -o '([a-z0-9-]*\.md)' docs/index.md | tr -d '()' | sort -u) && python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/index.md
see: ../README.md
-->

ahocorasick-ner tags the entries of your own word lists in a text, in one pass, with no model.

## Quickstart

```bash
uv pip install --prerelease=allow ahocorasick-ner
```

```python
from ahocorasick_ner import AhocorasickNER

ner = AhocorasickNER()
ner.add_word("artist", "Iron Maiden")
print(list(ner.tag("play iron maiden")))
```

```text
[{'start': 5, 'end': 15, 'word': 'iron maiden', 'label': 'artist'}]
```

## Pages

| Page | What you get there |
| :--- | :--- |
| [Tag text](usage.md) | The methods, the matching rules, save and load, and the limits. |
| [Backends](backends.md) | The C, NumPy and ONNX classes and how they differ. |
| [Datasets](datasets.md) | The loaders that fill a tagger from Hugging Face datasets, and the loaders that fail. |
| [OVOS plugin](opm.md) | The intent transformer for OpenVoiceOS. |

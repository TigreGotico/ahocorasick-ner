# Tag text

<!-- agent-hint
covers: how to add entries, tag text, save the automaton, and which matches the tagger keeps
source: ahocorasick_ner/__init__.py:AhocorasickNER
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/usage.md
see: backends.md
-->

This page shows the methods of `AhocorasickNER` and the rules that decide which matches it returns.

## Example

```python
from ahocorasick_ner import AhocorasickNER

ner = AhocorasickNER()
for label, text in [("artist", "Iron Maiden"), ("album", "The Number of the Beast"),
                    ("word", "number"), ("name", "Jo")]:
    ner.add_word(label, text)

text = "Jo plays The Number of the Beast by iron maiden"
for entity in ner.tag(text):
    print(entity["word"], entity["label"], entity["start"], entity["end"])
print([e["word"] for e in ner.tag(text, min_word_len=2)])
```

```text
The Number of the Beast album 9 31
iron maiden artist 36 46
['Jo', 'The Number of the Beast', 'iron maiden']
```

## Methods

| Method | What it does |
| :--- | :--- |
| `AhocorasickNER(case_sensitive=False)` | Makes an empty tagger. |
| `add_word(label, example)` | Adds one entry. |
| `fit()` | Builds the automaton. `tag` calls it when it is necessary. |
| `tag(haystack, min_word_len=5)` | Yields a dictionary with `start`, `end`, `word` and `label` for each match. |
| `save(path)`, `load(path)` | Writes and reads the automaton. |

`word` is the text as it is in the input. `start` and `end` are character indexes, and `end` is the last character.

## Matching rules

1. Without `case_sensitive`, the tagger compares the lower-case entry with the lower-case text.
2. An entry shorter than `min_word_len` characters does not match.
3. A match must not touch a letter, a digit or `_`. `iron` matches in `iron-will` and not in `my_iron`.
4. The tagger takes the longest match first. A shorter match that shares a character with it is dropped.
5. Of two matches of the same length that overlap, the one that starts first stays.
6. The result is in text order.

## Save and load

Call `fit` before `save`. Give `load` an object with the same `case_sensitive` value as the object that saved.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from ahocorasick_ner import AhocorasickNER

with TemporaryDirectory() as folder:
    path = str(Path(folder) / "cities.ahocorasick")
    ner = AhocorasickNER()
    ner.add_word("city", "Lisbon")
    ner.fit()
    ner.save(path)

    loaded = AhocorasickNER()
    loaded.load(path)
    print(list(loaded.tag("a train to Lisbon")))
```

```text
[{'start': 11, 'end': 16, 'word': 'Lisbon', 'label': 'city'}]
```

The file is a pickle. Load only files that you trust, because a pickle can run code.

## Limits

- The match is exact. A spelling error or an inflected form does not match.
- The result holds no nested or overlapping entities.
- With one text under two labels, `AhocorasickNER` keeps the last label.
- `AhocorasickNER` does not store `case_sensitive` in the file.
- A file saved without `fit` raises `AttributeError` at the first `tag` after `load`.
- `tag` on a tagger with no entry raises `AttributeError`.
- Do not call `add_word` while another thread calls `tag`.

`examples/benchmark.py` times the backends on your machine.

---
[Home](index.md) · [Backends →](backends.md)

# OVOS plugin

<!-- agent-hint
covers: what the intent transformer does in OpenVoiceOS and how to enable it
source: ahocorasick_ner/opm.py, pyproject.toml
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/opm.md
see: usage.md
-->

The package registers the intent transformer `ovos-ahocorasick-ner-plugin` in the `opm.transformer.intent` group.
It adds the entities that a skill registered to the data of the matched intent.

## Example

```bash
uv pip install --prerelease=allow "ahocorasick-ner[opm]"
```

```python
from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_plugin_manager.templates.pipeline import IntentHandlerMatch
from ovos_utils.fakebus import FakeBus
from ahocorasick_ner.opm import AhocorasickNERTransformer

bus = FakeBus()
plugin = AhocorasickNERTransformer()
plugin.bind(bus)
bus.emit(Message("padatious:register_entity",
                 {"name": "artist_name", "samples": ["Iron Maiden"],
                  "lang": "en-US", "skill_id": "music.skill"}))

intent = IntentHandlerMatch(match_type="music.skill:play", match_data={},
                            skill_id="music.skill", utterance="play iron maiden",
                            updated_session=Session(lang="en-US"))
print(plugin.transform(intent).match_data)
```

```text
{'artist_name': 'iron maiden'}
```

## Enable the plugin

Add the plugin to `mycroft.conf`:

```json
{
  "intent_transformers": {
    "ovos-ahocorasick-ner-plugin": {}
  }
}
```

## What it does

1. It listens to `padatious:register_entity`. OVOS skills send this message for their `.entity` files.
2. It expands each sample with `expand` from `ovos-spec-tools`.
3. It keeps one `AhocorasickNER` for each language and skill.
4. After a match, it tags the utterance with the tagger of the skill that matched.
5. It writes `{label: word}` into `match_data`, so the handler reads `message.data["artist_name"]`.

The label is the entity name. Two matches with one label leave the last one.

## Limits

- The plugin reads no configuration keys of its own. It uses the default `min_word_len` of 5, so shorter entities do not match.
- It ignores `blacklisted_words` in the registration.
- It uses the C backend and compares without case.

---
[← Datasets](datasets.md) · [Home](index.md)

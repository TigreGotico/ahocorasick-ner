# Datasets

<!-- agent-hint
covers: which loader classes work, what they download, which labels they add, and which loaders fail
source: ahocorasick_ner/datasets.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/datasets.md
see: opm.md
-->

This page shows how to fill a tagger from a dataset, and lists the loaders of `ahocorasick_ner.datasets` that work and that fail.
Each loader is an `AhocorasickNER` that fills itself.

## Example

This loader holds its list in the code, so it downloads nothing.

```python
from ahocorasick_ner.datasets import ProgrammingLanguageNER

ner = ProgrammingLanguageNER()
print([e["word"] for e in ner.tag("I write Python and Haskell", min_word_len=2)])
```

```text
['Python', 'Haskell']
```

The other loaders need the `datasets` extra and network access. They need no Hugging Face account.

```bash
uv pip install --prerelease=allow "ahocorasick-ner[datasets]"
```

```python
from ahocorasick_ner.datasets import MetalArchivesBandsNER

ner = MetalArchivesBandsNER(genre="Doom Metal")
for entity in ner.tag("I saw Dawnrider in Lisbon"):
    print(entity)
```

```text
Loaded 200 metal bands (genre=Doom Metal)
{'start': 6, 'end': 14, 'word': 'Dawnrider', 'label': 'metal_band'}
```

## Load any dataset

`GenericHFDatasetNER` reads one text column of any Hugging Face dataset. It can keep only the rows where `filter_column` is equal to `filter_value`.
You can add your own words to a loader after it is made.

```python
from ahocorasick_ner.datasets import GenericHFDatasetNER

ner = GenericHFDatasetNER("metal_band", "TigreGotico/metal-archives-bands", column="name",
                          filter_column="country", filter_value="Portugal")
ner.add_word("metal_band", "Moonspell")
print([e["word"] for e in ner.tag("Dawnrider and Moonspell play in Lisbon")])
```

```text
Loaded 37 metal_band entities from TigreGotico/metal-archives-bands (filtered by country=Portugal)
['Dawnrider', 'Moonspell']
```

## Arguments

Each loader takes `path` and `case_sensitive`. With `path`, the loader reads that file if it exists.
Otherwise it downloads the data and writes the file.
A file from `EncyclopediaMetallvmNER`, `MusicNER` or `ImdbNER` fails with `AttributeError` when you read it,
because these three save before `fit`. For them, build without `path`, call `fit`, then call `save`.

## Loaders that work

| Domain | Class | Dataset | Labels | Filters |
| :--- | :--- | :--- | :--- | :--- |
| Music | `EncyclopediaMetallvmNER` | `Jarbas/metal-archives-tracks`, `Jarbas/metal-archives-bands` | `artist_name`, `track_name`, `album_name`, `album_type`, `music_genre`, `record_label` |  |
| Music | `MusicNER` | The two above, `Jarbas/jazz-music-archives`, `Jarbas/prog-archives`, `Jarbas/classic-composers`, `Jarbas/trance_tracks` | `artist_name`, `track_name`, `album_name`, `album_type`, `music_genre`, `record_label` |  |
| Music | `MetalArchivesBandsNER` | `TigreGotico/metal-archives-bands` | `metal_band` | `genre`, `formed_year_min`, `formed_year_max` |
| Music | `MetalArchivesTrackNER` | `TigreGotico/metal-archives-tracks` | `metal_band`, `metal_track`, `metal_album` | `album_type`, such as `Full-length` or `Demo` |
| Music | `JazzNER` | `TigreGotico/jazz-music-archives` | `jazz_artist`, `jazz_genre` |  |
| Music | `ProgRockNER` | `TigreGotico/prog-archives` | `prog_artist`, `prog_genre` |  |
| Music | `SpotifyTracksNER` | `maharshipandya/spotify-tracks-dataset` | `track_name` | `popularity_min`, `popularity_max`, `energy_min`, `danceability_min`, `acousticness_min`, `valence_min`, `explicit` |
| Film | `ImdbNER` | `Jarbas/movie_actors`, `movie_directors`, `movie_producers`, `movie_writers`, `movie_composers` | `movie_actor`, `movie_director`, `movie_producer`, `movie_writer`, `movie_composer` |  |
| Film | `MovieActorNER` | `TigreGotico/movie_actors` | `movie_actor` | `gender`: `female` or `male`, in lower case |
| Film | `MovieDirectorNER` | `TigreGotico/movie_directors` | `movie_director` |  |
| Film | `MovieComposerNER` | `TigreGotico/movie_composers` | `movie_composer` |  |
| Other | `GeoNamesNER` | `vladislav-savko/geonames-all-cities` | `location` |  |
| Other | `PersonNamesNER` | `Hobson/surname-nationality` | `person_name` |  |
| Other | `ProgrammingLanguageNER` | A list in the code, no download | `programming_language` |  |
| Other | `GenericHFDatasetNER` | The `hf_dataset` argument | The `entity_type` argument | `filter_column`, `filter_value` |

A filter compares the exact text, with case. The names `Jarbas/...` and `TigreGotico/...` are in the code.
Hugging Face redirects them to the `LeData` organization.

These filters load nothing, because the dataset has no column with the name that the loader reads:

| Filter | Column in the dataset |
| :--- | :--- |
| `origin` of `MetalArchivesBandsNER` | `country`. Use `GenericHFDatasetNER`, as in the example above. |
| `band_origin` of `MetalArchivesTrackNER` | None. |
| `genre` of `SpotifyTracksNER` | `track_genre`. Use `GenericHFDatasetNER`. |

`SpotifyTracksNER` adds no artists and no genres for the same reason. `tag` on a loader with no entry raises `AttributeError`.

## Loaders that do not work

| Class | What happens | Reason |
| :--- | :--- | :--- |
| `CompanyNamesNER` | It loads nothing. | `nbroad/company_names` has only the columns `tokens` and `ner_tags`. |
| `RecipeIngredientsNER` | `RuntimeError` | `mbien/recipe_nlg` and `m3hrdadfi/recipe_nlg_lite` need a dataset script, and the `datasets` library does not run scripts. |
| `FoodProductsNER` | `AttributeError` | `openfoodfacts/product-database` has no `train` split, so the loader reads the split names as rows. |
| `BC5CDRMedicalNER` | `DatasetNotFoundError` | Hugging Face serves no public dataset with the name `BC5CDR`. The `entity_type` argument accepts only `Disease` or `Chemical`. |
| `WikidataEntityNER` and each `Wikidata...NER` class | `ValueError` | The `datasets` library cannot read the `labels` column of `Wikimedians/wikidata-all`. |

The Wikidata classes take the QID of a type from the code. Six of these QIDs name another entity:

| Label | QID in the code | What the QID is |
| :--- | :--- | :--- |
| `Plant` | Q7432 | species |
| `Disease` | Q12078 | cancer |
| `BodyPart` | Q4891 | a person |
| `Landmark` | Q570116 | tourist attraction |
| `Instrument` | Q11649 | Nirvana, the band |
| `FamilyRelation` | Q1038 | zirconium |

---
[← Backends](backends.md) · [Home](index.md) · [OVOS plugin →](opm.md)

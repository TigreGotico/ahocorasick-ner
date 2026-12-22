# Datasets

<!-- agent-hint
covers: which loader classes exist, what they download and which labels they add
source: ahocorasick_ner/datasets.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/datasets.md
see: opm.md
-->

This page lists the classes of `ahocorasick_ner.datasets`. Each one is an `AhocorasickNER` that fills itself from a dataset.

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

The other loaders need the `datasets` extra and network access, and many of the datasets are large.

```bash
uv pip install --prerelease=allow "ahocorasick-ner[datasets]"
```

```python
from ahocorasick_ner.datasets import MetalArchivesBandsNER

ner = MetalArchivesBandsNER(origin="Portugal")
for entity in ner.tag("I saw Moonspell last night"):
    print(entity)
```

## Arguments

Each loader takes `path` and `case_sensitive`. With `path`, the loader reads that file if it exists.
Otherwise it downloads the data and writes the file.
A file from `EncyclopediaMetallvmNER`, `MusicNER` or `ImdbNER` fails with `AttributeError` when you read it,
because these three save before `fit`. For them, build without `path`, call `fit`, then call `save`.

## Loaders

| Domain | Class | Dataset | Labels | Extra arguments |
| :--- | :--- | :--- | :--- | :--- |
| Music | `EncyclopediaMetallvmNER` | `Jarbas/metal-archives-tracks`, `Jarbas/metal-archives-bands` | `artist_name`, `track_name`, `album_name`, `album_type`, `music_genre`, `record_label` |  |
| Music | `MusicNER` | The two above, `Jarbas/jazz-music-archives`, `Jarbas/prog-archives`, `Jarbas/classic-composers`, `Jarbas/trance_tracks` | `artist_name`, `track_name`, `album_name`, `album_type`, `music_genre`, `record_label` |  |
| Music | `MetalArchivesBandsNER` | `TigreGotico/metal-archives-bands` | `metal_band` | `origin`, `genre`, `formed_year_min`, `formed_year_max` |
| Music | `MetalArchivesTrackNER` | `TigreGotico/metal-archives-tracks` | `metal_band`, `metal_track`, `metal_album` | `band_origin`, `album_type` |
| Music | `JazzNER` | `TigreGotico/jazz-music-archives` | `jazz_artist`, `jazz_genre` |  |
| Music | `ProgRockNER` | `TigreGotico/prog-archives` | `prog_artist`, `prog_genre` |  |
| Music | `SpotifyTracksNER` | `maharshipandya/spotify-tracks-dataset` | `track_name`, `artist_name`, `music_genre` | `genre`, `popularity_min`, `popularity_max`, `energy_min`, `danceability_min`, `acousticness_min`, `valence_min`, `explicit` |
| Film | `ImdbNER` | `Jarbas/movie_actors`, `movie_directors`, `movie_producers`, `movie_writers`, `movie_composers` | `movie_actor`, `movie_director`, `movie_producer`, `movie_writer`, `movie_composer` |  |
| Film | `MovieActorNER` | `TigreGotico/movie_actors` | `movie_actor` | `gender` |
| Film | `MovieDirectorNER` | `TigreGotico/movie_directors` | `movie_director` |  |
| Film | `MovieComposerNER` | `TigreGotico/movie_composers` | `movie_composer` |  |
| Other | `CompanyNamesNER` | `nbroad/company_names`, `byrneml/company_names` | `company` |  |
| Other | `RecipeIngredientsNER` | `mbien/recipe_nlg`, `m3hrdadfi/recipe_nlg_lite` | `ingredient` | `source` |
| Other | `FoodProductsNER` | `openfoodfacts/product-database` | `food_product`, `brand` | `allergen`, `vegan`, `vegetarian`, `organic`, `country` |
| Other | `GeoNamesNER` | `vladislav-savko/geonames-all-cities`, `bstds/geonames` | `location` |  |
| Other | `PersonNamesNER` | `Hobson/surname-nationality` | `person_name` |  |
| Other | `ProgrammingLanguageNER` | A list in the code, no download | `programming_language` |  |
| Other | `BC5CDRMedicalNER` | `BC5CDR` | The `entity_type` argument | `entity_type` |
| Other | `GenericHFDatasetNER` | The `hf_dataset` argument | The `entity_type` argument | `column`, `filter_column`, `filter_value` |

`BC5CDR` is the dataset name in the code. Hugging Face does not serve a public dataset with that name.

## Wikidata loaders

`WikidataEntityNER(entity_type, wikidata_qid=None, lang="en")` reads `Wikimedians/wikidata-all` and keeps the items
whose `instance_of` is the QID. It takes the label in `lang`, or the English label. These classes set the label and the QID.

| Class | Label | QID |
| :--- | :--- | :--- |
| `WikidataAnimalNER` | `Animal` | Q729 |
| `WikidataPlantNER` | `Plant` | Q7432 |
| `WikidataCountryNER` | `Country` | Q6256 |
| `WikidataCityNER` | `City` | Q515 |
| `WikidataPersonNER` | `Person` | Q5 |
| `WikidataProfessionNER` | `Profession` | Q28640 |
| `WikidataDiseaseNER` | `Disease` | Q12078 |
| `WikidataLanguageNER` | `Language` | Q315 |
| `WikidataSportNER` | `Sport` | Q349 |
| `WikidataBodyPartNER` | `BodyPart` | Q4891 |
| `WikidataLandmarkNER` | `Landmark` | Q570116 |
| `WikidataUniversityNER` | `University` | Q3918 |
| `WikidataMuseumNER` | `Museum` | Q33506 |
| `WikidataAuthorNER` | `Author` | Q36180 |
| `WikidataBookNER` | `Book` | Q571 |
| `WikidataPublisherNER` | `Publisher` | Q2085381 |
| `WikidataAthleteNER` | `Athlete` | Q2066131 |
| `WikidataSportsTeamNER` | `SportsTeam` | Q12973014 |
| `WikidataMovieNER` | `Movie` | Q11424 |
| `WikidataMusicalNER` | `Instrument` | Q11649 |
| `WikidataCompanyNER` | `Company` | Q783794 |
| `WikidataFamilyRelationNER` | `FamilyRelation` | Q1038 |

`WikidataEntityNER` knows the QID of these `entity_type` values without `wikidata_qid`:
`animal`, `plant`, `body_part`, `family_relation`, `country`, `city`, `profession`, `disease`, `sport`, `instrument`, `language` and `color`.

---
[← Backends](backends.md) · [Home](index.md) · [OVOS plugin →](opm.md)

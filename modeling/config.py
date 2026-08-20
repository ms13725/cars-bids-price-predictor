"""Shared make/model/file registry, consumed by both scrape_exotic_makes.py and
modeling/features.py so the two can't drift out of sync."""

from typing import NamedTuple, Optional


class MakeSource(NamedTuple):
    make: str
    model: Optional[str]
    file: str


# Original 7 makes scraped before the exotic-make expansion.
EXISTING_SOURCES = [
    MakeSource("bmw", None, "bimmer.jsonl"),
    MakeSource("chevrolet", "corvette", "corvette.jsonl"),
    MakeSource("mazda", None, "mazda.jsonl"),
    MakeSource("porsche", None, "porsche.jsonl"),
    MakeSource("volvo", None, "volvo.jsonl"),
    MakeSource("dodge", "viper", "dodge_viper.jsonl"),
    MakeSource("audi", "r8", "audi_r8.jsonl"),
]

# Cars & Bids skews toward exotic/luxury inventory - these makes round out the
# dataset to better reflect what the site actually auctions. "acura"/"nissan"
# are model-scoped (nsx/gt-r) since a bare make search for either returns
# mostly non-exotic daily drivers.
NEW_EXOTIC_SOURCES = [
    MakeSource("ferrari", None, "ferrari.jsonl"),
    MakeSource("lamborghini", None, "lamborghini.jsonl"),
    MakeSource("mclaren", None, "mclaren.jsonl"),
    MakeSource("aston martin", None, "aston_martin.jsonl"),
    MakeSource("bentley", None, "bentley.jsonl"),
    MakeSource("rolls-royce", None, "rolls_royce.jsonl"),
    MakeSource("maserati", None, "maserati.jsonl"),
    MakeSource("mercedes-benz", None, "mercedes_benz.jsonl"),
    MakeSource("jaguar", None, "jaguar.jsonl"),
    MakeSource("lotus", None, "lotus.jsonl"),
    MakeSource("acura", "nsx", "acura_nsx.jsonl"),
    MakeSource("nissan", "gt-r", "nissan_gtr.jsonl"),
    MakeSource("lexus", None, "lexus.jsonl"),
    MakeSource("alfa romeo", None, "alfa_romeo.jsonl"),
    MakeSource("tesla", None, "tesla.jsonl"),
    MakeSource("land rover", None, "land_rover.jsonl"),
    MakeSource("cadillac", None, "cadillac.jsonl"),
]

ALL_SOURCES = EXISTING_SOURCES + NEW_EXOTIC_SOURCES

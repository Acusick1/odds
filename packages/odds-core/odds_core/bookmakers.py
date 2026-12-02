"""Bookmaker roles shared by validators, feature selection and the MCP tools."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from types import MappingProxyType

from odds_core.vocabulary import PRICE_SOURCES, Source

EXCHANGE_BOOKMAKERS: frozenset[str] = frozenset(
    {"betfair_exchange", "betdaq", "smarkets", "matchbook"}
)
POLYMARKET_BOOKMAKER = "polymarket"
PREDICTION_MARKET_BOOKMAKERS: frozenset[str] = frozenset({POLYMARKET_BOOKMAKER})
# Venues that quote no meaningful overround.
ZERO_MARGIN_BOOKMAKERS: frozenset[str] = EXCHANGE_BOOKMAKERS | PREDICTION_MARKET_BOOKMAKERS
# Venues a UK bettor cannot bet on, so never a retail price to find edges against.
NON_BETTABLE_BOOKMAKERS: frozenset[str] = frozenset({"pinnacle", POLYMARKET_BOOKMAKER})
# The sharp books the agent's tools read a sharp price from, in priority order.
SHARP_BOOKMAKERS: tuple[str, ...] = ("pinnacle", "betfair_exchange")

# Keys different sources use for one book, mapped to the key used everywhere else.
BOOKMAKER_ALIASES: dict[str, str] = {
    "betfair_ex_uk": "betfair_exchange",
    "betfair": "betfair_sportsbook",
    "betfair_sb_uk": "betfair_sportsbook",
    "betfred_uk": "betfred",
    "betmgmuk": "betmgm",
    "ladbrokes_uk": "ladbrokes",
    "sport888": "888sport",
    "7betuk": "7bet",
}
# UK-licensed sportsbooks a UK bettor can take a price from, by canonical key.
UK_RETAIL_BOOKMAKERS: frozenset[str] = frozenset(
    {
        "10bet",
        "7bet",
        "888sport",
        "allbritishcasino",
        "bet365",
        "betano",
        "betfair_sportsbook",
        "betfred",
        "betmgm",
        "betuk",
        "betvictor",
        "betway",
        "boylesports",
        "bwin",
        "coral",
        "ladbrokes",
        "midnite",
        "paddypower",
        "skybet",
        "spreadex",
        "unibet_uk",
        "williamhill",
    }
)


class BookSet(StrEnum):
    """A named set of the roster books a candidate takes retail prices from."""

    UK_RETAIL = "uk_retail"
    ODDS_API_UK = "odds_api_uk"


BOOK_SETS: Mapping[BookSet, frozenset[str]] = MappingProxyType(
    {
        BookSet.UK_RETAIL: UK_RETAIL_BOOKMAKERS,
        # The roster books the Odds API's ``uk`` region returns.
        BookSet.ODDS_API_UK: frozenset(
            {
                "williamhill",
                "betway",
                "coral",
                "ladbrokes",
                "888sport",
                "paddypower",
                "boylesports",
                "unibet_uk",
                "skybet",
                "betvictor",
                "betfair_sportsbook",
                "betfred",
            }
        ),
    }
)


# The Odds API names US BetMGM ``betmgm``, the key OddsPortal and FDUK give BetMGM UK.
ODDS_API_KEY_ALIASES: dict[str, str] = {"betmgm": "betmgm_us"}


# The Odds API keys its bookmaker list names in two regions, by region pair
# (https://the-odds-api.com/sports-odds-data/bookmaker-apis.html, read 2026-12-02). A response
# names a book by key alone, so a request for both regions of a pair cannot tell their books apart.
ODDS_API_KEYS_SHARED_BY_REGIONS: Mapping[frozenset[str], frozenset[str]] = MappingProxyType(
    {
        frozenset({"uk", "eu"}): frozenset({"sport888", "betvictor", "matchbook", "williamhill"}),
        frozenset({"us", "eu"}): frozenset({"betonlineag", "mybookieag"}),
        frozenset({"us2", "eu"}): frozenset({"betanysports"}),
        frozenset({"fr", "eu"}): frozenset({"betclic_fr", "pmu_fr", "unibet_fr", "winamax_fr"}),
        frozenset({"de", "eu"}): frozenset({"tipico_de", "winamax_de"}),
        frozenset({"se", "eu"}): frozenset({"betsson", "leovegas_se", "nordicbet", "unibet_se"}),
    }
)


def require_distinct_odds_api_region_keys(regions: Iterable[str]) -> None:
    """Raise ``ValueError`` if two of ``regions`` name books by a shared Odds API key."""
    requested = set(regions)
    clashes = [
        f"{'/'.join(sorted(pair))} ({', '.join(sorted(keys))})"
        for pair, keys in ODDS_API_KEYS_SHARED_BY_REGIONS.items()
        if pair <= requested
    ]
    if clashes:
        raise ValueError(f"Odds API regions share bookmaker keys: {'; '.join(sorted(clashes))}")


# Odds API keys that differ from the pipeline's bookmaker keys, rewritten in its responses as
# they are fetched. Kept apart from the alias maps above.
ODDS_API_BOOKMAKER_KEY_MAP: dict[str, str] = {
    "betfair_ex_uk": "betfair_exchange",
    "betfair_ex_eu": "betfair_exchange",
    # The Odds API's key for the exchange before it split the Betfair books (early history).
    "betfair": "betfair_exchange",
    "ladbrokes_uk": "ladbrokes",
    "betfred_uk": "betfred",
    "sport888": "888sport",
}

# Per source, every key a source names a book by mapped to the book's canonical key; price rows
# store only canonical keys.
BOOKMAKER_ALIASES_BY_SOURCE: Mapping[Source, Mapping[str, str]] = MappingProxyType(
    {
        source: MappingProxyType(
            {**BOOKMAKER_ALIASES, **ODDS_API_BOOKMAKER_KEY_MAP, **ODDS_API_KEY_ALIASES}
            if source is Source.ODDS_API
            else dict(BOOKMAKER_ALIASES)
        )
        for source in PRICE_SOURCES
    }
)


def canonical_bookmaker(source: Source, key: str) -> str:
    """The canonical key of the book ``source`` names ``key``."""
    return BOOKMAKER_ALIASES_BY_SOURCE[source].get(key, key)

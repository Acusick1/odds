"""Centralized team name normalization.

Maps source-specific team names to pipeline canonical names (short forms
stored in the events table). Whitespace cleanup applied before alias lookup.
Passthrough for names that are already canonical.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# Each league's canonical names are listed in odds_core.league_teams.LEAGUE_TEAMS. EPL and
# MLB names are The Odds API's.
#
# Pipeline canonical names of the other football leagues are The Odds API's spellings
# ("Atlético Madrid", "Borussia Monchengladbach"), except that a club already canonical in
# another league keeps that name in every league (an EPL club's name in the Championship and
# League One, a Championship club's in League One), since this map ignores the league (``LEAGUE_TEAM_ALIASES`` is the exception). Aliases
# cover the football-data.co.uk and OddsPortal spellings of every club in those leagues' 2024-26
# seasons, and the Odds API's own variants ("Girona FC" in its second division). A club promoted
# since keeps the spelling of the source that first stored it: OddsPortal's ("Bolton",
# "Schalke"), or in La Liga ESPN's ("Racing Santander"). ESPN's, Betfair's and the Odds API's
# spellings of every club in the 2026-27 seasons are aliases, as are the football-data.co.uk and
# Odds API spellings of every club in the 2021-22 to 2023-24 seasons.
# The leagues loaded only for the Odds API backfill (League One and Two, the Scottish
# Premiership, the 2. Bundesliga, Serie B, the Segunda, Ligue 2, the Eredivisie, the Belgian,
# Portuguese, Turkish and Greek top flights) have the football-data.co.uk and Odds API
# spellings of every club from 2021-22 to 2026-27. Where the Odds API spells one club two ways
# (Wimbledon, Cheltenham), one is canonical. The Segunda's "Villarreal" is Villarreal B.
#
# Pipeline canonical NBA names are The Odds API's full names ("Boston Celtics"). OddsPortal and
# Betfair already use them, so only the "LA" spellings of the two Los Angeles
# teams need an alias. A bare nickname ("Wolves") is not an alias here: this map is
# shared across sports and "Wolves" is the canonical EPL name.

# Alias -> canonical. Keys are lowercased for case-insensitive lookup.
# Cross-sport aliases share one map; lowercased keys do not collide between
# the leagues' canonical sets.
_TEAM_ALIASES: dict[str, str] = {
    # ---- EPL: OddsPortal / football-data.co.uk / ESPN / FBref / Betfair variants
    "afc bournemouth": "Bournemouth",
    "brighton & hove albion": "Brighton",
    "brighton and hove albion": "Brighton",
    "cardiff city": "Cardiff",
    "coventry city": "Coventry",
    "huddersfield town": "Huddersfield",
    "hull city": "Hull",
    "ipswich town": "Ipswich",
    "leicester city": "Leicester",
    "leeds united": "Leeds",
    "man city": "Manchester City",
    "man united": "Manchester Utd",
    "man utd": "Manchester Utd",
    "manchester united": "Manchester Utd",
    "newcastle united": "Newcastle",
    "newcastle utd": "Newcastle",
    "norwich city": "Norwich",
    "nott'm forest": "Nottingham",
    "nott'ham forest": "Nottingham",
    "nottm forest": "Nottingham",
    "nottingham forest": "Nottingham",
    "sheff utd": "Sheffield Utd",
    "sheffield united": "Sheffield Utd",
    "stoke city": "Stoke",
    "swansea city": "Swansea",
    "tottenham hotspur": "Tottenham",
    "spurs": "Tottenham",
    "west bromwich albion": "West Brom",
    "west ham united": "West Ham",
    "wolverhampton wanderers": "Wolves",
    # ---- Championship: clubs without an EPL canonical name above
    "birmingham": "Birmingham City",
    "blackburn": "Blackburn Rovers",
    "charlton": "Charlton Athletic",
    "derby": "Derby County",
    "oxford": "Oxford United",
    "oxford utd": "Oxford United",
    "plymouth": "Plymouth Argyle",
    "preston": "Preston North End",
    "qpr": "Queens Park Rangers",
    "sheffield weds": "Sheffield Wednesday",
    "sheffield wed": "Sheffield Wednesday",
    "wrexham": "Wrexham AFC",
    "bolton wanderers": "Bolton",
    "lincoln city": "Lincoln",
    "rotherham": "Rotherham United",
    "wigan": "Wigan Athletic",
    "luton town": "Luton",
    "west bromwich": "West Brom",
    # ---- La Liga
    "alaves": "Alavés",
    "ath bilbao": "Athletic Bilbao",
    "ath. bilbao": "Athletic Bilbao",
    "ath madrid": "Atlético Madrid",
    "atl. madrid": "Atlético Madrid",
    "atletico madrid": "Atlético Madrid",
    "betis": "Real Betis",
    "bétis": "Real Betis",
    "celta": "Celta Vigo",
    "celta de vigo": "Celta Vigo",
    "elche": "Elche CF",
    "espanol": "Espanyol",
    "girona fc": "Girona",
    "leganes": "Leganés",
    "osasuna": "CA Osasuna",
    "sociedad": "Real Sociedad",
    "valladolid": "Real Valladolid",
    "real valladolid cf": "Real Valladolid",
    "vallecano": "Rayo Vallecano",
    "athletic club": "Athletic Bilbao",
    "a coruna": "Deportivo La Coruña",
    "dep. a coruna": "Deportivo La Coruña",
    "deportivo": "Deportivo La Coruña",
    "la coruna": "Deportivo La Coruña",
    "malaga": "Málaga",
    "almeria": "Almería",
    "cadiz": "Cádiz CF",
    "granada": "Granada CF",
    "real racing club de santander": "Racing Santander",
    "santander": "Racing Santander",
    # ---- Serie A
    "ac monza": "Monza",
    "atalanta": "Atalanta BC",
    "inter": "Inter Milan",
    "milan": "AC Milan",
    "roma": "AS Roma",
    "verona": "Hellas Verona",
    "hellas verona fc": "Hellas Verona",
    "internazionale": "Inter Milan",
    "fc internazionale": "Inter Milan",
    # ---- Bundesliga
    "bochum": "VfL Bochum",
    "dortmund": "Borussia Dortmund",
    "ein frankfurt": "Eintracht Frankfurt",
    "fc koln": "1. FC Köln",
    "freiburg": "SC Freiburg",
    "hamburg": "Hamburger SV",
    "heidenheim": "1. FC Heidenheim",
    "fc heidenheim": "1. FC Heidenheim",
    "hertha": "Hertha Berlin",
    "darmstadt": "SV Darmstadt 98",
    "hoffenheim": "TSG Hoffenheim",
    "leverkusen": "Bayer Leverkusen",
    "m'gladbach": "Borussia Monchengladbach",
    "b. monchengladbach": "Borussia Monchengladbach",
    "mainz": "FSV Mainz 05",
    "st pauli": "FC St. Pauli",
    "st. pauli": "FC St. Pauli",
    "stuttgart": "VfB Stuttgart",
    "wolfsburg": "VfL Wolfsburg",
    "1. fc union berlin": "Union Berlin",
    "borussia mönchengladbach": "Borussia Monchengladbach",
    "fc augsburg": "Augsburg",
    "fc cologne": "1. FC Köln",
    "hamburg sv": "Hamburger SV",
    "mgladbach": "Borussia Monchengladbach",
    "fc schalke 04": "Schalke",
    "sc paderborn": "Paderborn",
    "sc paderborn 07": "Paderborn",
    "schalke 04": "Schalke",
    "sv elversberg": "Elversberg",
    # ---- Ligue 1
    "lens": "RC Lens",
    "monaco": "AS Monaco",
    "paris sg": "Paris Saint Germain",
    "psg": "Paris Saint Germain",
    "reims": "Stade de Reims",
    "st etienne": "Saint Etienne",
    "aj auxerre": "Auxerre",
    "ajaccio": "AC Ajaccio",
    "estac troyes": "Troyes",
    "le havre ac": "Le Havre",
    "le mans fc": "Le Mans",
    "paris saint-germain": "Paris Saint Germain",
    "paris st-g": "Paris Saint Germain",
    "stade rennais": "Rennes",
    # ---- League One: football-data.co.uk and Odds API variants
    "accrington": "Accrington Stanley",
    "bradford": "Bradford City",
    "bristol rvs": "Bristol Rovers",
    "bromley": "Bromley FC",
    "burton": "Burton Albion",
    "cambridge": "Cambridge United",
    "carlisle": "Carlisle United",
    "cheltenham": "Cheltenham Town",
    "doncaster": "Doncaster Rovers",
    "exeter": "Exeter City",
    "forest green": "Forest Green Rovers",
    "mansfield": "Mansfield Town",
    "northampton": "Northampton Town",
    "peterboro": "Peterborough United",
    "shrewsbury": "Shrewsbury Town",
    "stockport": "Stockport County FC",
    "wimbledon": "AFC Wimbledon",
    "wycombe": "Wycombe Wanderers",
    # ---- League Two: football-data.co.uk and Odds API variants
    "chesterfield": "Chesterfield FC",
    "colchester": "Colchester United",
    "crewe": "Crewe Alexandra",
    "grimsby": "Grimsby Town",
    "harrogate": "Harrogate Town",
    "hartlepool": "Hartlepool United",
    "oldham": "Oldham Athletic",
    "salford": "Salford City",
    "scunthorpe": "Scunthorpe United",
    "sutton": "Sutton United",
    "swindon": "Swindon Town",
    "tranmere": "Tranmere Rovers",
    "york": "York City",
    # ---- Scottish Premiership: football-data.co.uk and Odds API variants
    "dundee": "Dundee FC",
    "falkirk": "Falkirk F.C.",
    # ---- 2. Bundesliga: football-data.co.uk and Odds API variants
    "bielefeld": "Arminia Bielefeld",
    "braunschweig": "Eintracht Braunschweig",
    "cottbus": "FC Energie Cottbus",
    "darmstadt 98": "SV Darmstadt 98",
    "dresden": "Dynamo Dresden",
    "fortuna dusseldorf": "Fortuna Düsseldorf",
    "greuther furth": "Greuther Fürth",
    "hannover": "Hannover 96",
    "ingolstadt": "FC Ingolstadt 04",
    "kaiserslautern": "1. FC Kaiserslautern",
    "karlsruhe": "Karlsruher SC",
    "magdeburg": "1. FC Magdeburg",
    "nurnberg": "1. FC Nürnberg",
    "osnabruck": "VfL Osnabrück",
    "preußen münster": "SC Preußen Münster",
    "regensburg": "Jahn Regensburg",
    "sandhausen": "SV Sandhausen",
    "ulm": "SSV Ulm 1846",
    "wehen": "Wehen Wiesbaden",
    # ---- Serie B: football-data.co.uk and Odds API variants
    "catanzaro": "US Catanzaro 1929",
    "cesena": "Cesena FC",
    "feralpisalo": "Feralpisalò",
    "spal": "SPAL",
    "sudtirol": "Südtirol",
    # ---- Segunda Division: football-data.co.uk and Odds API variants
    "alcorcon": "Alcorcón",
    "amorebieta": "SD Amorebieta",
    "andorra": "Andorra CF",
    "burgos": "Burgos CF",
    "cartagena": "FC Cartagena",
    "castellon": "CD Castellón",
    "celta b": "Celta Fortuna",
    "ceuta": "AD Ceuta FC",
    "cordoba": "Córdoba",
    "eibar": "SD Eibar",
    "eldense": "CD Eldense",
    "ferrol": "Racing de Ferrol",
    "fuenlabrada": "CF Fuenlabrada",
    "huesca": "SD Huesca",
    "ibiza": "UD Ibiza",
    "mirandes": "CD Mirandés",
    "ponferradina": "SD Ponferradina",
    "rcd espanyol": "Espanyol",
    "sabadell": "Sabadell FC",
    "sociedad b": "Real Sociedad B",
    "sp gijon": "Sporting Gijón",
    "villarreal b": "Villarreal",
    # ---- Ligue 2: football-data.co.uk and Odds API variants
    "annecy": "Annecy FC",
    "bastia": "SC Bastia",
    "caen": "SM Caen",
    "dijon": "Dijon FCO",
    "dunkerque": "USL Dunkerque",
    "guingamp": "EA Guingamp",
    "laval": "Stade Lavallois",
    "martigues": "FC Martigues",
    "nimes": "Nîmes Olympique",
    "quevilly rouen": "US Quevilly-Rouen",
    "rodez": "Rodez AF",
    # ---- Eredivisie: football-data.co.uk and Odds API variants
    "cambuur": "SC Cambuur",
    "den haag": "ADO Den Haag",
    "for sittard": "Fortuna Sittard",
    "heracles": "Heracles Almelo",
    "nijmegen": "NEC Nijmegen",
    "telstar": "SC Telstar",
    "twente": "FC Twente Enschede",
    "utrecht": "FC Utrecht",
    "vitesse": "Vitesse Arnhem",
    "volendam": "FC Volendam",
    "waalwijk": "RKC Waalwijk",
    "zwolle": "FC Zwolle",
    # ---- Belgian Pro League: football-data.co.uk and Odds API variants
    "antwerp": "Royal Antwerp",
    "beerschot va": "Beerschot Wilrijk",
    "beveren": "SK Beveren",
    "cercle brugge": "Cercle Brugge KSV",
    "kortrijk": "KV Kortrijk",
    "mechelen": "KV Mechelen",
    "oud-heverlee leuven": "Leuven",
    "raal la louviere": "RAAL La Louvière",
    "seraing": "Seraing United",
    "st truiden": "Sint Truiden",
    "st. gilloise": "Union Saint-Gilloise",
    "standard": "Standard Liege",
    "waasland-beveren": "SK Beveren",
    "waregem": "SV Zulte-Waregem",
    # ---- Primeira Liga: football-data.co.uk and Odds API variants
    "academico viseu": "Académico de Viseu",
    "avs": "AVS Futebol SAD",
    "aves": "AVS Futebol SAD",
    "boavista": "Boavista Porto",
    "estrela": "CF Estrela",
    "famalicao": "Famalicão",
    "farense": "SC Farense",
    "guimaraes": "Vitória SC",
    "maritimo": "CS Maritimo",
    "moreirense": "Moreirense FC",
    "pacos ferreira": "Pacos de Ferreira",
    "porto": "FC Porto",
    "rio ave": "Rio Ave FC",
    "sp braga": "Braga",
    "sp lisbon": "Sporting Lisbon",
    # ---- Super Lig: football-data.co.uk and Odds API variants
    "ad. demirspor": "Adana Demirspor",
    "altay": "Altay Izmir",
    "amedspor": "Amed SK",
    "ankaragucu": "Ankaragücü",
    "besiktas": "Besiktas JK",
    "bodrumspor": "Bodrum FK",
    "buyuksehyr": "Basaksehir",
    "corum": "Çorum FK",
    "erzurumspor": "Erzurum BB",
    "eyupspor": "Eyüpspor",
    "gaziantep": "Gazişehir Gaziantep",
    "genclerbirligi": "Genclerbirligi SK",
    "goztep": "Goztepe",
    "karagumruk": "Fatih Karagümrük",
    "kasimpasa": "Kasimpasa SK",
    "konyaspor": "Torku Konyaspor",
    "rizespor": "Çaykur Rizespor",
    "umraniyespor": "Ümraniyespor",
    # ---- Greek Super League: football-data.co.uk and Odds API variants
    "aek": "AEK Athens",
    "apollon": "Apollon Smyrnis",
    "aris": "Aris Thessaloniki",
    "athens kallithea": "Athens Kallithea FC",
    "atromitos": "Atromitos Athens",
    "giannina": "PAS Giannina",
    "ionikos": "Ionikos Nikea",
    "iraklis": "Iraklis FC",
    "kalamata": "Kalamata FC",
    "kifisia": "AE Kifisia FC",
    "lamia": "PAS Lamia 1964",
    "larisa": "AEL",
    "levadeiakos": "Levadiakos",
    "olympiakos": "Olympiakos Piraeus",
    "panetolikos": "Panetolikos Agrinio",
    "panserraikos": "Panserraikos FC",
    "paok": "PAOK Thessaloniki",
    "volos nfc": "Volos FC",
    # ---- MLB: Betfair short forms (and a few common variants)
    "arizona d'backs": "Arizona Diamondbacks",
    "cleveland indians": "Cleveland Guardians",
    "la angels": "Los Angeles Angels",
    "la dodgers": "Los Angeles Dodgers",
    "ny mets": "New York Mets",
    "ny yankees": "New York Yankees",
    "oakland athletics": "Athletics",
    "st louis cardinals": "St.Louis Cardinals",
    "st. louis cardinals": "St.Louis Cardinals",
    # ---- NBA: "LA" spellings of the Los Angeles teams
    "la clippers": "Los Angeles Clippers",
    "la lakers": "Los Angeles Lakers",
    "l.a. clippers": "Los Angeles Clippers",
    "l.a. lakers": "Los Angeles Lakers",
}


def normalize_team_name(name: str) -> str:
    """Normalize a team name to pipeline canonical form.

    Collapses whitespace then does case-insensitive alias lookup.
    Returns the canonical name, or the cleaned name unchanged if no alias matches.

    >>> normalize_team_name("Wolves")
    'Wolves'
    >>> normalize_team_name("  manchester   united ")
    'Manchester Utd'
    >>> normalize_team_name("Wolverhampton Wanderers")
    'Wolves'
    >>> normalize_team_name("Arsenal")
    'Arsenal'
    """
    cleaned = " ".join(name.split())
    canonical = _TEAM_ALIASES.get(cleaned.lower())
    if canonical is not None:
        return canonical
    return cleaned


# The Odds API's spelling of a club that differs from the global map's in one league, by sport
# key. Keys are lowercased spellings, as in ``_TEAM_ALIASES``, and values are canonical names of
# that league's ``odds_core.league_teams.LEAGUE_TEAMS``.
LEAGUE_TEAM_ALIASES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        # Celta B, the reserve side, is "Celta Vigo" in the 2026-27 Segunda
        "soccer_spain_segunda_division": MappingProxyType({"celta vigo": "Celta Fortuna"}),
    }
)


def league_team_name(name: str, sport_key: str) -> str:
    """Normalize a team name as ``normalize_team_name`` does, reading the league's own aliases
    (``LEAGUE_TEAM_ALIASES``) first.

    >>> league_team_name("Celta Vigo", "soccer_spain_segunda_division")
    'Celta Fortuna'
    >>> league_team_name("Celta Vigo", "soccer_spain_la_liga")
    'Celta Vigo'
    """
    scoped = LEAGUE_TEAM_ALIASES.get(sport_key, {}).get(" ".join(name.lower().split()))
    return scoped if scoped is not None else normalize_team_name(name)


def team_abbrev(name: str) -> str:
    """Derive a short abbreviation from a team name.

    Single-word names get 3 chars (e.g. "Arsenal" -> "ARS").
    Multi-word names use first 3 chars of first + last word
    (e.g. "Manchester United" -> "MANUNI").
    """
    words = name.split()
    if len(words) == 1:
        return words[0][:3].upper()
    return (words[0][:3] + words[-1][:3]).upper()

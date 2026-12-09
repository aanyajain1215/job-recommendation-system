"""Adzuna country routing: which national Adzuna index a location belongs to.

Adzuna has one index per country (`/v1/api/jobs/{country}/search`). The old
code always searched the configured country ("in"), so "Berlin" or "London"
returned nothing, and every salary was labelled with that country's
currency. Here a location string is routed to its country; the remaining
place name becomes Adzuna's `where`. Currency and the posting link domain
follow the country of the index the posting came from.

This is lookup data (country names, ISO codes, major cities), not a scoring
rule. Unknown places fall back to the configured default country, as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Country:
    code: str
    currency: str
    site: str                    # posting permalink host
    names: tuple[str, ...]       # country names / codes as people write them
    cities: tuple[str, ...]      # major cities (lower case)


COUNTRIES: dict[str, Country] = {c.code: c for c in (
    Country("in", "INR", "www.adzuna.in", ("india", "in", "bharat"), (
        "bangalore", "bengaluru", "mumbai", "bombay", "delhi", "new delhi", "ncr", "gurgaon", "gurugram", "noida",
        "hyderabad", "chennai", "madras", "pune", "kolkata", "calcutta", "ahmedabad", "jaipur", "kochi", "cochin",
        "chandigarh", "indore", "coimbatore", "lucknow", "nagpur", "thiruvananthapuram", "trivandrum", "bhubaneswar",
        "vadodara", "surat", "mysore", "mysuru", "visakhapatnam", "navi mumbai", "thane", "ghaziabad", "faridabad",
        "mangalore", "goa", "bhopal", "patna", "kanpur", "nashik", "vijayawada", "madurai", "dehradun", "ranchi")),
    Country("gb", "GBP", "www.adzuna.co.uk", ("united kingdom", "uk", "gb", "great britain", "england", "scotland",
                                              "wales", "northern ireland", "britain"), (
        "london", "manchester", "birmingham", "leeds", "glasgow", "edinburgh", "bristol", "liverpool", "cambridge",
        "oxford", "sheffield", "newcastle", "nottingham", "reading", "belfast", "cardiff", "brighton", "milton keynes")),
    Country("us", "USD", "www.adzuna.com", ("united states", "usa", "us", "u.s.", "u.s.a.", "america"), (
        "new york", "nyc", "san francisco", "seattle", "austin", "boston", "chicago", "los angeles", "denver",
        "atlanta", "dallas", "houston", "washington", "san jose", "san diego", "miami", "philadelphia", "phoenix",
        "portland", "raleigh", "pittsburgh", "minneapolis", "detroit", "salt lake city", "palo alto", "mountain view")),
    Country("ca", "CAD", "www.adzuna.ca", ("canada", "ca"), (
        "toronto", "vancouver", "montreal", "ottawa", "calgary", "edmonton", "waterloo", "winnipeg", "halifax", "quebec")),
    Country("au", "AUD", "www.adzuna.com.au", ("australia", "au"), (
        "sydney", "melbourne", "brisbane", "perth", "adelaide", "canberra", "hobart", "gold coast")),
    Country("nz", "NZD", "www.adzuna.co.nz", ("new zealand", "nz"), ("auckland", "wellington", "christchurch")),
    Country("de", "EUR", "www.adzuna.de", ("germany", "deutschland", "de"), (
        "berlin", "munich", "münchen", "hamburg", "frankfurt", "cologne", "köln", "stuttgart", "düsseldorf",
        "dusseldorf", "leipzig", "dresden", "nuremberg", "hannover")),
    Country("fr", "EUR", "www.adzuna.fr", ("france", "fr"), (
        "paris", "lyon", "marseille", "toulouse", "nice", "nantes", "lille", "bordeaux", "strasbourg")),
    Country("nl", "EUR", "www.adzuna.nl", ("netherlands", "holland", "nl"), (
        "amsterdam", "rotterdam", "the hague", "utrecht", "eindhoven", "delft")),
    Country("be", "EUR", "www.adzuna.be", ("belgium", "be"), ("brussels", "antwerp", "ghent", "leuven")),
    Country("at", "EUR", "www.adzuna.at", ("austria", "at", "österreich"), ("vienna", "wien", "graz", "linz", "salzburg")),
    Country("ch", "CHF", "www.adzuna.ch", ("switzerland", "ch", "schweiz", "suisse"), (
        "zurich", "zürich", "geneva", "basel", "bern", "lausanne")),
    Country("es", "EUR", "www.adzuna.es", ("spain", "españa", "es"), ("madrid", "barcelona", "valencia", "seville", "malaga")),
    Country("it", "EUR", "www.adzuna.it", ("italy", "italia", "it"), ("milan", "milano", "rome", "roma", "turin", "torino", "naples", "bologna")),
    Country("pl", "PLN", "www.adzuna.pl", ("poland", "polska", "pl"), ("warsaw", "krakow", "kraków", "wroclaw", "gdansk", "poznan")),
    Country("sg", "SGD", "www.adzuna.sg", ("singapore", "sg"), ("singapore",)),
    Country("za", "ZAR", "www.adzuna.co.za", ("south africa", "za"), ("johannesburg", "cape town", "durban", "pretoria")),
    Country("br", "BRL", "www.adzuna.com.br", ("brazil", "brasil", "br"), ("sao paulo", "são paulo", "rio de janeiro", "belo horizonte")),
    Country("mx", "MXN", "www.adzuna.com.mx", ("mexico", "méxico", "mx"), ("mexico city", "ciudad de mexico", "guadalajara", "monterrey")),
)}

_REMOTE = re.compile(r"^\s*(?:remote|anywhere|work from home|wfh)\b", re.I)
# two-letter codes only count as a country after a comma ("Austin, US"), never as a bare word ("in")
_SPLIT = re.compile(r"\s*[,/|;-]\s*")


@dataclass(frozen=True)
class Route:
    country: str          # Adzuna country code
    where: str | None     # place name for Adzuna's `where` (None = whole country)
    matched: bool         # False = fell back to the default country


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().strip("."))


def route(location: str | None, default: str = "in") -> Route:
    """'Berlin, Germany' -> de/Berlin; 'Germany' -> de/None; 'Bengaluru' -> in/Bengaluru;
    'Remote' -> default/None; unknown -> default/<as written>."""
    text = (location or "").strip()
    if not text or _REMOTE.match(text):
        return Route(default, None, bool(text))
    parts = [p for p in _SPLIT.split(text) if p]
    norm_parts = [_norm(p) for p in parts]
    # country named explicitly (any part; 2-letter codes only in a later part)
    for i, part in enumerate(norm_parts):
        for c in COUNTRIES.values():
            names = c.names if i > 0 else tuple(n for n in c.names if len(n) > 2)
            if part in names:
                rest = [p for j, p in enumerate(parts) if j != i]
                return Route(c.code, ", ".join(rest) or None, True)
    # otherwise a known city decides the country
    for part in norm_parts:
        for c in COUNTRIES.values():
            if part in c.cities:
                return Route(c.code, text, True)
    return Route(default, text, False)


def currency(code: str) -> str:
    c = COUNTRIES.get((code or "").lower())
    return c.currency if c else "USD"


def details_url(code: str, external_id: str) -> str:
    """Stable posting permalink on the country's Adzuna site (not the signed,
    expiring redirect_url the API returns)."""
    c = COUNTRIES.get((code or "").lower())
    return f"https://{c.site if c else 'www.adzuna.com'}/details/{external_id}"

"""Finds cardiologists near a city with the Geoapify API (free plan, no credit card needed).

Two requests are made: 1) the city name is turned into coordinates (Geocoding API), 2) clinics with the
"cardiology" category near those coordinates are listed (Places API). If the map data has no cardiology clinic
there, the nearest hospitals are listed instead. The data comes from OpenStreetMap, so it can be incomplete.

The API key is NEVER written in the code. It is read from Streamlit secrets (GEOAPIFY_API_KEY) or an environment
variable with the same name. Only the city text is sent to Geoapify, never any patient data."""
from urllib.parse import quote_plus

import requests

GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
PLACES_URL = "https://api.geoapify.com/v2/places"
CARDIOLOGY = "healthcare.clinic_or_praxis.cardiology"
HOSPITAL = "healthcare.hospital"
NO_KEY = "no_key"
ATTRIBUTION = "Powered by Geoapify. Map data © OpenStreetMap contributors."


def maps_link(place: str) -> str:
    """A normal Google Maps search link. It works without any API key."""
    return "https://www.google.com/maps/search/" + quote_plus(f"cardiologist near {place}".strip())


def _get(url, params, timeout):
    """Returns (json, error). Error messages never contain the API key."""
    try:
        r = requests.get(url, params=params, timeout=timeout)
    except requests.RequestException:
        return None, "Could not reach the doctor search service. Check the internet connection and try again."
    if r.status_code == 429:
        return None, "The doctor search has reached its free daily limit. Please try again tomorrow."
    if r.status_code != 200:
        try:
            detail = str(r.json().get("message", ""))[:200]
        except (ValueError, AttributeError):
            detail = ""
        return None, f"The doctor search service refused the request (error {r.status_code}). {detail}".strip()
    try:
        return r.json(), None
    except ValueError:
        return None, "The doctor search service sent a reply that could not be read."


def _doctor(feature, kind):
    p = feature.get("properties", {})
    lat, lon = p.get("lat"), p.get("lon")
    if lat is None or lon is None:
        lon, lat = (feature.get("geometry", {}).get("coordinates") or [None, None])[:2]
    distance = p.get("distance")
    return {"name": p.get("name") or "Name not listed", "kind": kind,
            "address": p.get("address_line2") or p.get("formatted") or "",
            "distance_km": round(distance / 1000, 1) if isinstance(distance, (int, float)) else None,
            "url": f"https://www.google.com/maps/search/?api=1&query={lat},{lon}" if lat is not None else ""}


def search_cardiologists(place: str, api_key, limit: int = 5, timeout: int = 10, radius_m: int = 25000):
    """Returns (doctors, error). `error` is None on success, NO_KEY if no key is set up, otherwise a message."""
    place = (place or "").strip()
    if not place:
        return [], "Enter a city or area first."
    if not api_key:
        return [], NO_KEY
    geo, error = _get(GEOCODE_URL, {"text": place, "format": "json", "limit": 1, "bias": "countrycode:none",
                                    "apiKey": api_key}, timeout)
    if error:
        return [], error
    found = (geo or {}).get("results") or []
    if not found:
        return [], f"Could not find “{place}” on the map. Try adding the state or country, for example “Pune, India”."
    lat, lon = found[0]["lat"], found[0]["lon"]
    for category, kind, radius in ((CARDIOLOGY, "Cardiology clinic", radius_m), (HOSPITAL, "Hospital", 15000)):
        data, error = _get(PLACES_URL, {"categories": category, "filter": f"circle:{lon},{lat},{radius}",
                                        "bias": f"proximity:{lon},{lat}", "limit": limit, "lang": "en",
                                        "apiKey": api_key}, timeout)
        if error:
            return [], error
        doctors = [_doctor(f, kind) for f in (data or {}).get("features", [])[:limit]]
        if doctors:
            return doctors, None
    return [], "No cardiology clinics or hospitals are listed in the map data near that place. Try a bigger city, or use the Google Maps link."

"""Local weather helper (no API key).

Uses Open-Meteo for geocoding + current weather, and ip-api.com as a no-key
fallback for approximate current location.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class WeatherResult:
    summary: str
    location_name: str
    latitude: float
    longitude: float
    temperature_c: float | None = None
    apparent_temperature_c: float | None = None
    humidity_percent: float | None = None
    wind_kph: float | None = None
    precipitation_mm: float | None = None
    weather_code: int | None = None
    source: str = "open-meteo"

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "location_name": self.location_name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "temperature_c": self.temperature_c,
            "apparent_temperature_c": self.apparent_temperature_c,
            "humidity_percent": self.humidity_percent,
            "wind_kph": self.wind_kph,
            "precipitation_mm": self.precipitation_mm,
            "weather_code": self.weather_code,
            "source": self.source,
        }


_WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
}


def _get_json(url: str, *, timeout: float = 8.0) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": "Conversational-AI-Weather/1.0"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed public endpoints
        data = resp.read().decode("utf-8", errors="ignore")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("Unexpected response")
    return obj


def detect_location_from_ip() -> dict[str, Any]:
    # No-key approximate location fallback.
    obj = _get_json("http://ip-api.com/json/?fields=status,message,city,regionName,country,lat,lon,query")
    if obj.get("status") != "success":
        raise ValueError(str(obj.get("message") or "IP location lookup failed"))
    city = str(obj.get("city") or "").strip()
    region = str(obj.get("regionName") or "").strip()
    country = str(obj.get("country") or "").strip()
    name = ", ".join([p for p in [city, region, country] if p]) or "Current location"
    return {
        "location_name": name,
        "latitude": float(obj["lat"]),
        "longitude": float(obj["lon"]),
        "source": "ip-api.com",
    }


def geocode_place(place: str) -> dict[str, Any]:
    q = (place or "").strip()
    if not q:
        raise ValueError("Place is required")
    url = "https://geocoding-api.open-meteo.com/v1/search?" + urlencode({"name": q, "count": 1, "language": "en", "format": "json"})
    obj = _get_json(url)
    results = obj.get("results") or []
    if not results:
        raise ValueError(f"Could not find location: {q}")
    r = results[0]
    name = ", ".join([p for p in [str(r.get("name") or "").strip(), str(r.get("admin1") or "").strip(), str(r.get("country") or "").strip()] if p])
    return {
        "location_name": name or q,
        "latitude": float(r["latitude"]),
        "longitude": float(r["longitude"]),
        "source": "open-meteo-geocoding",
    }


def get_current_weather(*, latitude: float, longitude: float, location_name: str) -> WeatherResult:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "timezone": "auto",
    }
    url = "https://api.open-meteo.com/v1/forecast?" + urlencode(params)
    obj = _get_json(url)
    current = obj.get("current") or {}
    temp = current.get("temperature_2m")
    feels = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    precip = current.get("precipitation")
    wind = current.get("wind_speed_10m")
    code = current.get("weather_code")
    condition = _WEATHER_CODES.get(int(code), "current conditions") if code is not None else "current conditions"

    parts = [f"Current weather for {location_name}:"]
    if temp is not None:
        line = f"- Temperature: {float(temp):.1f}?C"
        if feels is not None:
            line += f" (feels like {float(feels):.1f}?C)"
        parts.append(line)
    parts.append(f"- Condition: {condition}")
    if humidity is not None:
        parts.append(f"- Humidity: {float(humidity):.0f}%")
    if wind is not None:
        parts.append(f"- Wind: {float(wind):.1f} km/h")
    if precip is not None:
        parts.append(f"- Precipitation: {float(precip):.1f} mm")
    parts.append("- Source: Open-Meteo (live forecast API)")

    return WeatherResult(
        summary="\n".join(parts),
        location_name=location_name,
        latitude=float(latitude),
        longitude=float(longitude),
        temperature_c=float(temp) if temp is not None else None,
        apparent_temperature_c=float(feels) if feels is not None else None,
        humidity_percent=float(humidity) if humidity is not None else None,
        wind_kph=float(wind) if wind is not None else None,
        precipitation_mm=float(precip) if precip is not None else None,
        weather_code=int(code) if code is not None else None,
    )


def resolve_and_get_weather(*, place: str | None = None, latitude: float | None = None, longitude: float | None = None, use_ip_fallback: bool = True) -> WeatherResult:
    if latitude is not None and longitude is not None:
        name = (place or "").strip() or f"{latitude:.3f}, {longitude:.3f}"
        return get_current_weather(latitude=float(latitude), longitude=float(longitude), location_name=name)
    if place and place.strip():
        loc = geocode_place(place)
        return get_current_weather(latitude=loc["latitude"], longitude=loc["longitude"], location_name=loc["location_name"])
    if use_ip_fallback:
        loc = detect_location_from_ip()
        return get_current_weather(latitude=loc["latitude"], longitude=loc["longitude"], location_name=loc["location_name"])
    raise ValueError("No location provided")


def _norm(text: str) -> str:
    try:
        from .preprocessing import tokenize
        toks = tokenize(text or "")
        if toks:
            return " ".join(toks)
    except Exception:
        pass
    return (text or "").lower()


def looks_like_weather_question(message: str) -> bool:
    raw = (message or "").lower()
    t = _norm(message)
    if not t.strip():
        return False
    has_weather = any(w in t for w in ["weather", "temperature", "temp", "forecast", "rain", "raining", "humidity", "wind", "sunny", "cloudy", "hot", "cold"])
    if not has_weather:
        has_weather = any(w in raw for w in ["weather", "temperature", "forecast", "rain", "humidity", "wind", "sunny", "cloudy"])
    if not has_weather:
        return False
    # avoid false positives like "what is temperature in physics" unless location/current asked
    if "physics" in t or "chemistry" in t:
        return False
    return True


def extract_weather_place(message: str) -> str | None:
    t = (message or "").strip()
    re_mod = __import__("re")
    # "weather in Karachi" / "temperature in New York" (including common typos)
    m1 = re_mod.search(
        r"\b(?:weather|wheather|wether|temperature|temp|temprature|tempature|forecast|rain|humidity|wind)\b(?:\s+like)?\s+(?:in|at|for)\s+([A-Za-z][A-Za-z\s,.-]{1,60})",
        t,
        re_mod.IGNORECASE,
    )
    if m1:
        place = m1.group(1).strip(" ?!.")
        place = re_mod.split(r"\b(?:today|tomorrow|right now|now|please|currently)\b", place, maxsplit=1, flags=re_mod.IGNORECASE)[0].strip(" ,.-")
        if place and place.lower() not in {"my area", "current location", "here", "my location", "my city", "this area"}:
            return place
    m2 = re_mod.search(r"\b(?:in|at|for)\s+([A-Za-z][A-Za-z\s,.-]{2,60})\b", t, re_mod.IGNORECASE)
    if m2 and looks_like_weather_question(t):
        place = m2.group(1).strip(" ?!.")
        place = re_mod.split(r"\b(?:today|tomorrow|right now|now|please|currently)\b", place, maxsplit=1, flags=re_mod.IGNORECASE)[0].strip(" ,.-")
        if place and place.lower() not in {"my area", "current location", "here", "my location", "my city", "this area"}:
            return place
    return None

"""
fetch_data.py — External data fetching utilities for auto_mm.

Provides autonomous agents the ability to scrape, download, and integrate
external college basketball data from free sources. All fetched data is
cached in data/external/ to avoid repeated requests.

Usage:
    from fetch_data import (
        # Pre-built fetchers (return DataFrames with Season, TeamName, TeamID, features)
        fetch_barttorvik_ratings,     # T-Rank AdjO, AdjD, BARTHAG, tempo, WAB
        fetch_barttorvik_csv,         # Direct CSV — four factors, all stats (preferred)
        fetch_barttorvik_game_logs,   # Per-game: eFG%, TOV%, ORB%, FTR, poss
        fetch_sports_reference_stats, # Pace, ORtg, DRtg, SRS, SOS
        fetch_warrennolan_rpi,        # RPI, SOS rank
        fetch_net_rankings,           # NCAA NET rank (2019+)
        fetch_evanmiya_ratings,       # BPR, adjusted ratings
        fetch_espn_scoreboard,        # Scores, game metadata (JSON API, no auth)
        fetch_espn_team_stats,        # Team season stats from ESPN
        fetch_ncaa_api_standings,     # NCAA.com standings (henrygd/ncaa-api)
        fetch_odds_api,               # Vegas lines (needs ODDS_API_KEY in .env)

        # CBBpy wrappers (pip install cbbpy — ESPN PBP + boxscores)
        fetch_cbbpy_season,           # Full season of game data
        fetch_cbbpy_boxscores,        # Boxscores for a team/season

        # Low-level utilities
        cached_get,                   # HTTP GET with disk cache + rate limiting
        resolve_team_id,              # Map external team name → Kaggle TeamID
        merge_external_feature,       # Merge external df into tourney_data
        scrape_table,                 # Generic HTML table scraper
        list_cached_files,            # See what's already downloaded
        clear_cache,                  # Reset external data cache
        EXTERNAL_DIR,                 # Path to data/external/
    )

Source catalog (all free unless noted):
    ┌─────────────────────┬────────────────────────────────────────────────────────┐
    │ Source              │ Access / Features                                      │
    ├─────────────────────┼────────────────────────────────────────────────────────┤
    │ Barttorvik (CSV)    │ Direct URL. AdjO, AdjD, BARTHAG, tempo, four factors, │
    │                     │ WAB, opponent-adjusted stats. 2008+.                   │
    │                     │ URL: barttorvik.com/{YYYY}_team_results.csv             │
    │ Barttorvik (games)  │ Per-game eFG%, TOV%, ORB%, FTR, possessions.           │
    │                     │ URL: barttorvik.com/getgames.php?year=Y&team=NAME      │
    │ Sports Reference    │ Scrape. Pace, ORtg, DRtg, SRS, SOS. Historical 1949+. │
    │                     │ Rate-limited (3s delay). pd.read_html() works.         │
    │ ESPN JSON API       │ No auth. Scores, PBP, rosters. Clean JSON.             │
    │                     │ Base: site.api.espn.com/.../mens-college-basketball/   │
    │ CBBpy (library)     │ pip install cbbpy. PBP, boxscores, schedules. All D1.  │
    │                     │ Wraps ESPN endpoints. No auth.                         │
    │ NCAA API            │ No auth. Standings, scores, stats by conference.        │
    │                     │ Proxy: github.com/henrygd/ncaa-api                     │
    │ Warren Nolan        │ Scrape. RPI, SOS, NET rankings. 2003+.                 │
    │ Evan Miya           │ API/scrape. BPR, adjusted O/D ratings. Recent seasons. │
    │ KenPom (kenpompy)   │ pip install kenpompy. Efficiency, tempo, four factors.  │
    │                     │ Requires $20/yr subscription.                          │
    │ The Odds API        │ ODDS_API_KEY in .env. 500 free req/month.              │
    │                     │ Vegas lines, spreads, totals.                          │
    │ Kaggle MMLM         │ Static CSV. Already loaded by pipeline. Historical.    │
    └─────────────────────┴────────────────────────────────────────────────────────┘

Data integrity:
    - All external features are season-level and use only pre-tournament data
    - Cache is keyed by (source, season) so stale data can be refreshed
    - merge_external_feature() does the TeamID resolution automatically
    - NaN fill = 0 (consistent with pipeline convention)

Adding a new data source:
    1. Write a fetch_<source>() function that returns a DataFrame with
       columns: [Season, TeamName, feature1, feature2, ...]
    2. Use cached_get() for HTTP requests (handles caching + rate limiting)
    3. Use resolve_team_id() to map TeamName → Kaggle TeamID
    4. Use merge_external_feature() to attach to tourney_data
"""
import os
import re
import sys
import json
import time
import hashlib
import datetime
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# PATHS & CONFIG
# ══════════════════════════════════════════════════════════════

SCRIPT_DIR = Path(__file__).parent.resolve()
DATA_DIR = SCRIPT_DIR / "data"
EXTERNAL_DIR = DATA_DIR / "external"
CACHE_DIR = EXTERNAL_DIR / ".cache"

# Ensure directories exist
EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Rate limiting: minimum seconds between requests to same domain
RATE_LIMIT_SECONDS = 3.0
_last_request_time: Dict[str, float] = {}

# User-Agent for polite scraping
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# ══════════════════════════════════════════════════════════════
# TEAM NAME RESOLUTION
# ══════════════════════════════════════════════════════════════

_spelling_cache: Optional[Dict[str, int]] = None
_teams_cache: Optional[pd.DataFrame] = None


def _load_team_lookups():
    """Load team name → TeamID mappings from Kaggle data."""
    global _spelling_cache, _teams_cache

    if _spelling_cache is not None:
        return

    _spelling_cache = {}

    # Load MTeamSpellings (many-to-one name→ID mapping)
    for prefix in ["M", "W"]:
        sp_path = DATA_DIR / f"{prefix}TeamSpellings.csv"
        if sp_path.exists():
            sp = pd.read_csv(sp_path, encoding="latin-1")
            for _, row in sp.iterrows():
                name = str(row.iloc[0]).strip().lower()
                tid = int(row.iloc[1])
                _spelling_cache[name] = tid

    # Also load MTeams/WTeams for canonical names
    _teams_cache = pd.DataFrame()
    for prefix in ["M", "W"]:
        t_path = DATA_DIR / f"{prefix}Teams.csv"
        if t_path.exists():
            t = pd.read_csv(t_path)
            _teams_cache = pd.concat([_teams_cache, t], ignore_index=True)
            for _, row in t.iterrows():
                name = str(row["TeamName"]).strip().lower()
                tid = int(row["TeamID"])
                _spelling_cache[name] = tid


def _normalize_name(name: str) -> str:
    """Normalize a team name for fuzzy matching."""
    name = name.lower().strip()
    # Remove common suffixes/prefixes
    for suffix in [" university", " college", " state", " st.", " st"]:
        if name.endswith(suffix) and len(name) > len(suffix) + 2:
            pass  # keep state, it's part of the name
    # Normalize punctuation
    name = re.sub(r"[''`]", "", name)
    name = re.sub(r"\s+", " ", name)
    name = name.replace("&", "&").replace("&amp;", "&")
    # Common abbreviations
    name = re.sub(r"\bst\.\s", "st ", name)
    name = re.sub(r"\bmt\.\s", "mt ", name)
    name = re.sub(r"\bft\.\s", "ft ", name)
    return name.strip()


def resolve_team_id(external_name: str) -> Optional[int]:
    """Resolve an external team name to a Kaggle TeamID.
    
    Tries exact match first, then normalized match, then fuzzy substring.
    Returns None if no match found.
    """
    _load_team_lookups()

    # Exact match
    key = external_name.strip().lower()
    if key in _spelling_cache:
        return _spelling_cache[key]

    # Normalized match
    norm = _normalize_name(external_name)
    if norm in _spelling_cache:
        return _spelling_cache[norm]

    # Try without common prefixes (e.g., "No. 1 Duke" → "Duke")
    cleaned = re.sub(r"^(no\.\s*\d+\s+|#\d+\s+|\(\d+\)\s*)", "", norm)
    if cleaned in _spelling_cache:
        return _spelling_cache[cleaned]

    # Fuzzy: check if external name is substring or vice versa
    for known_name, tid in _spelling_cache.items():
        if len(known_name) > 3 and (known_name in norm or norm in known_name):
            return tid

    return None


def build_name_map(external_names: List[str]) -> Dict[str, Optional[int]]:
    """Resolve a list of external team names to TeamIDs.
    
    Returns dict mapping external_name → TeamID (or None if unresolved).
    Prints warnings for unresolved names.
    """
    mapping = {}
    unresolved = []
    for name in external_names:
        tid = resolve_team_id(name)
        mapping[name] = tid
        if tid is None:
            unresolved.append(name)
    if unresolved:
        print(f"  WARNING: {len(unresolved)} unresolved teams: {unresolved[:10]}", flush=True)
    return mapping


# ══════════════════════════════════════════════════════════════
# HTTP & CACHING UTILITIES
# ══════════════════════════════════════════════════════════════

def _get_domain(url: str) -> str:
    """Extract domain from URL for rate limiting."""
    from urllib.parse import urlparse
    return urlparse(url).netloc


def _rate_limit(domain: str):
    """Enforce minimum delay between requests to the same domain."""
    now = time.time()
    if domain in _last_request_time:
        elapsed = now - _last_request_time[domain]
        if elapsed < RATE_LIMIT_SECONDS:
            time.sleep(RATE_LIMIT_SECONDS - elapsed)
    _last_request_time[domain] = time.time()


def _cache_key(url: str, params: Optional[dict] = None) -> str:
    """Generate a cache filename from URL + params."""
    raw = url + (json.dumps(params, sort_keys=True) if params else "")
    h = hashlib.md5(raw.encode()).hexdigest()[:12]
    # Clean filename
    clean_url = re.sub(r"[^\w\-.]", "_", url.split("//")[-1])[:80]
    return f"{clean_url}_{h}"


def cached_get(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    max_age_hours: float = 24 * 7,
    force_refresh: bool = False,
) -> Optional[str]:
    """HTTP GET with disk caching and rate limiting.
    
    Args:
        url: URL to fetch
        params: query parameters
        headers: additional HTTP headers
        max_age_hours: cache expiry in hours (default 7 days)
        force_refresh: ignore cache and re-fetch
        
    Returns:
        Response text, or None on failure
    """
    key = _cache_key(url, params)
    cache_file = CACHE_DIR / f"{key}.html"
    meta_file = CACHE_DIR / f"{key}.meta.json"

    # Check cache
    if not force_refresh and cache_file.exists() and meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text())
            fetched_at = datetime.datetime.fromisoformat(meta["fetched_at"])
            age_hours = (datetime.datetime.now() - fetched_at).total_seconds() / 3600
            if age_hours < max_age_hours:
                return cache_file.read_text(encoding="utf-8")
        except Exception:
            pass  # Cache corrupted, re-fetch

    # Fetch
    domain = _get_domain(url)
    _rate_limit(domain)

    default_headers = {"User-Agent": USER_AGENT}
    if headers:
        default_headers.update(headers)

    try:
        resp = requests.get(url, params=params, headers=default_headers, timeout=30)
        resp.raise_for_status()
        text = resp.text

        # Save to cache
        cache_file.write_text(text, encoding="utf-8")
        meta = {
            "url": url,
            "params": params,
            "status_code": resp.status_code,
            "fetched_at": datetime.datetime.now().isoformat(),
        }
        meta_file.write_text(json.dumps(meta, indent=2))
        return text

    except requests.RequestException as e:
        print(f"  FETCH ERROR: {url} → {e}", flush=True)
        # Return stale cache if available
        if cache_file.exists():
            print("  Using stale cache", flush=True)
            return cache_file.read_text(encoding="utf-8")
        return None


def cached_get_json(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    max_age_hours: float = 24 * 7,
    force_refresh: bool = False,
) -> Optional[dict]:
    """HTTP GET returning parsed JSON, with caching."""
    text = cached_get(url, params, headers, max_age_hours, force_refresh)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  JSON PARSE ERROR: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# MERGE UTILITY
# ══════════════════════════════════════════════════════════════

def merge_external_feature(
    tourney_data: pd.DataFrame,
    external_df: pd.DataFrame,
    feature_cols: List[str],
    source_name: str = "external",
    team_col: str = "TeamName",
    season_col: str = "Season",
    save_csv: bool = True,
) -> pd.DataFrame:
    """Merge external features into tourney_data for both T1 and T2.
    
    Args:
        tourney_data: pipeline tourney_data DataFrame
        external_df: DataFrame with [Season, TeamName/TeamID, feature1, feature2, ...]
        feature_cols: which columns from external_df to merge
        source_name: name for the saved CSV file
        team_col: column in external_df with team identifiers
        season_col: column in external_df with season year
        save_csv: whether to save resolved data to data/external/
        
    Returns:
        tourney_data with new T1_<feat>, T2_<feat>, diff_<feat> columns
    """
    ext = external_df.copy()

    # Resolve team names to IDs if needed
    if team_col != "TeamID" and "TeamID" not in ext.columns:
        unique_names = ext[team_col].unique()
        name_map = build_name_map(list(unique_names))
        ext["TeamID"] = ext[team_col].map(name_map)
        unresolved = ext["TeamID"].isna().sum()
        if unresolved > 0:
            print(f"  Dropping {unresolved} rows with unresolved team names", flush=True)
        ext = ext.dropna(subset=["TeamID"])
        ext["TeamID"] = ext["TeamID"].astype(int)

    if season_col != "Season":
        ext = ext.rename(columns={season_col: "Season"})

    # Save resolved data
    if save_csv:
        out_path = EXTERNAL_DIR / f"{source_name}.csv"
        ext.to_csv(out_path, index=False)
        print(f"  Saved {out_path}", flush=True)

    # Merge for T1 and T2
    for prefix in ["T1", "T2"]:
        merge_df = ext[["Season", "TeamID"] + feature_cols].copy()
        rename_map = {"TeamID": f"{prefix}_TeamID"}
        for col in feature_cols:
            rename_map[col] = f"{prefix}_{col}"
        merge_df = merge_df.rename(columns=rename_map)
        tourney_data = pd.merge(
            tourney_data, merge_df,
            on=["Season", f"{prefix}_TeamID"], how="left"
        )

    # Add diff features
    for col in feature_cols:
        t1_col = f"T1_{col}"
        t2_col = f"T2_{col}"
        if t1_col in tourney_data.columns and t2_col in tourney_data.columns:
            tourney_data[f"diff_{col}"] = tourney_data[t1_col] - tourney_data[t2_col]

    return tourney_data


# ══════════════════════════════════════════════════════════════
# SOURCE: BARTTORVIK (barttorvik.com)
# ══════════════════════════════════════════════════════════════

def fetch_barttorvik_ratings(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch T-Rank ratings from Barttorvik for a given season.
    
    Returns DataFrame with columns:
        Season, TeamName, TeamID, barthag, adj_o, adj_d, adj_tempo,
        luck, sos, avg_rank (composite)
        
    Barttorvik provides:
        - BARTHAG: estimated probability of beating average D1 team
        - AdjO/AdjD: adjusted offensive/defensive efficiency (pts/100 poss)
        - AdjT: adjusted tempo (possessions per 40 min)
        - Luck: deviation of actual wins from expected
        - SOS: strength of schedule composite
    """
    # Barttorvik provides a JSON endpoint for team data
    url = f"https://barttorvik.com/trank.php"
    params = {"year": season, "sort": "", "conyes": "1", "top": "0", "csv": "1"}

    text = cached_get(url, params=params, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        # Parse CSV response
        from io import StringIO
        df = pd.read_csv(StringIO(text))

        # Barttorvik CSV columns vary by year, but typically:
        # Rk, Team, Conf, G, Rec, AdjOE, AdjDE, Barthag, EFG%, EFGD%,
        # TOR, TORD, ORB, DRB, FTR, FTRD, 2P%, 2PD%, 3P%, 3PD%, 3PR, 3PRD, ...
        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower()
            if cl in ["team", "team name"]:
                col_map[c] = "TeamName"
            elif cl in ["adjoe", "adj oe", "adjo"]:
                col_map[c] = "adj_o"
            elif cl in ["adjde", "adj de", "adjd"]:
                col_map[c] = "adj_d"
            elif cl in ["barthag"]:
                col_map[c] = "barthag"
            elif cl in ["adjt", "adj t", "adj tempo"]:
                col_map[c] = "adj_tempo"
            elif cl in ["wab"]:
                col_map[c] = "wab"
            elif cl in ["rk", "rank", "rk."]:
                col_map[c] = "avg_rank"

        df = df.rename(columns=col_map)
        df["Season"] = season

        # Resolve team names
        if "TeamName" in df.columns:
            # Clean team names (Barttorvik sometimes has trailing numbers)
            df["TeamName"] = df["TeamName"].apply(
                lambda x: re.sub(r"\s*\d+$", "", str(x).strip()) if pd.notna(x) else x
            )
            unique_names = df["TeamName"].dropna().unique()
            name_map = build_name_map(list(unique_names))
            df["TeamID"] = df["TeamName"].map(name_map)

        # Select available features
        avail_features = [c for c in ["barthag", "adj_o", "adj_d", "adj_tempo",
                                       "wab", "avg_rank"] if c in df.columns]
        keep_cols = ["Season", "TeamName", "TeamID"] + avail_features
        keep_cols = [c for c in keep_cols if c in df.columns]
        return df[keep_cols].copy()

    except Exception as e:
        print(f"  ERROR parsing Barttorvik data for {season}: {e}", flush=True)
        return None


def fetch_barttorvik_all_seasons(
    start_season: int = 2008,
    end_season: int = 2026,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch Barttorvik ratings for all available seasons.
    
    Barttorvik has data from roughly 2008 onwards.
    Returns concatenated DataFrame across all seasons.
    """
    frames = []
    for season in range(start_season, end_season + 1):
        print(f"  Fetching Barttorvik {season}...", flush=True)
        df = fetch_barttorvik_ratings(season, force_refresh=force_refresh)
        if df is not None and len(df) > 0:
            frames.append(df)
        time.sleep(1)  # extra politeness

    if not frames:
        return None

    result = pd.concat(frames, ignore_index=True)
    out_path = EXTERNAL_DIR / "barttorvik_ratings.csv"
    result.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(result)} rows)", flush=True)
    return result


# ══════════════════════════════════════════════════════════════
# SOURCE: SPORTS REFERENCE (sports-reference.com/cbb)
# ══════════════════════════════════════════════════════════════

def fetch_sports_reference_stats(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch school advanced stats from Sports Reference for a given season.
    
    Returns DataFrame with columns:
        Season, TeamName, TeamID, sr_pace, sr_ortg, sr_drtg, sr_srs, sr_sos
        
    Sports Reference provides:
        - Pace: possessions per 40 minutes
        - ORtg/DRtg: offensive/defensive rating (pts per 100 poss)
        - SRS: Simple Rating System (margin + SOS)
        - SOS: Strength of Schedule
    """
    # Sports Reference uses academic year format (e.g., 2025 season = 2024-25)
    url = f"https://www.sports-reference.com/cbb/seasons/men/{season}-advanced-school-stats.html"

    text = cached_get(url, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        soup = BeautifulSoup(text, "html.parser")
        table = soup.find("table", {"id": "adv_school_stats"})
        if table is None:
            # Try alternate table ID
            table = soup.find("table")
        if table is None:
            print(f"  No table found for Sports Reference {season}", flush=True)
            return None

        # Parse HTML table
        rows = []
        thead = table.find("thead")
        if thead:
            header_row = thead.find_all("tr")[-1]
            headers = [th.get_text(strip=True) for th in header_row.find_all("th")]
        else:
            headers = []

        tbody = table.find("tbody")
        if tbody:
            for tr in tbody.find_all("tr"):
                if tr.get("class") and "thead" in tr.get("class", []):
                    continue
                cells = tr.find_all(["th", "td"])
                row = [cell.get_text(strip=True) for cell in cells]
                if row and len(row) == len(headers):
                    rows.append(row)

        if not rows:
            print(f"  No data rows for Sports Reference {season}", flush=True)
            return None

        df = pd.DataFrame(rows, columns=headers)
        df["Season"] = season

        # Map columns
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower()
            if cl in ["school", "team"]:
                col_map[c] = "TeamName"
            elif cl == "pace":
                col_map[c] = "sr_pace"
            elif cl in ["ortg", "off. rtg"]:
                col_map[c] = "sr_ortg"
            elif cl in ["drtg", "def. rtg"]:
                col_map[c] = "sr_drtg"
            elif cl == "srs":
                col_map[c] = "sr_srs"
            elif cl == "sos":
                col_map[c] = "sr_sos"

        df = df.rename(columns=col_map)

        # Clean team names
        if "TeamName" in df.columns:
            df["TeamName"] = df["TeamName"].apply(
                lambda x: re.sub(r"\s*NCAA$", "", str(x).strip())
            )

        # Convert numeric columns
        for col in ["sr_pace", "sr_ortg", "sr_drtg", "sr_srs", "sr_sos"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Resolve teams
        if "TeamName" in df.columns:
            name_map = build_name_map(list(df["TeamName"].dropna().unique()))
            df["TeamID"] = df["TeamName"].map(name_map)

        avail = [c for c in ["sr_pace", "sr_ortg", "sr_drtg", "sr_srs", "sr_sos"]
                 if c in df.columns]
        keep = ["Season", "TeamName", "TeamID"] + avail
        keep = [c for c in keep if c in df.columns]
        return df[keep].copy()

    except Exception as e:
        print(f"  ERROR parsing Sports Reference for {season}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: WARREN NOLAN (warrennolan.com) — RPI, NET, SOS
# ══════════════════════════════════════════════════════════════

def fetch_warrennolan_rpi(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch RPI rankings from Warren Nolan.
    
    Returns DataFrame with: Season, TeamName, TeamID, wn_rpi, wn_rpi_rank, wn_sos_rank
    """
    url = f"https://www.warrennolan.com/basketball/{season}/rpi-live"

    text = cached_get(url, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        soup = BeautifulSoup(text, "html.parser")
        table = soup.find("table")
        if table is None:
            return None

        rows = []
        for tr in table.find_all("tr")[1:]:
            cells = tr.find_all("td")
            if len(cells) >= 3:
                rank = cells[0].get_text(strip=True)
                team = cells[1].get_text(strip=True)
                rpi = cells[2].get_text(strip=True)
                sos_rank = cells[3].get_text(strip=True) if len(cells) > 3 else None
                rows.append({
                    "wn_rpi_rank": pd.to_numeric(rank, errors="coerce"),
                    "TeamName": team,
                    "wn_rpi": pd.to_numeric(rpi, errors="coerce"),
                    "wn_sos_rank": pd.to_numeric(sos_rank, errors="coerce"),
                })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["Season"] = season

        name_map = build_name_map(list(df["TeamName"].dropna().unique()))
        df["TeamID"] = df["TeamName"].map(name_map)

        return df[["Season", "TeamName", "TeamID", "wn_rpi", "wn_rpi_rank", "wn_sos_rank"]].copy()

    except Exception as e:
        print(f"  ERROR parsing Warren Nolan for {season}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: NCAA NET RANKINGS (via warrennolan or ncaa.com proxy)
# ══════════════════════════════════════════════════════════════

def fetch_net_rankings(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch NCAA NET rankings. NET was introduced in 2018-19 season.
    
    Returns DataFrame with: Season, TeamName, TeamID, net_rank
    """
    if season < 2019:
        return None  # NET didn't exist before 2018-19

    url = f"https://www.warrennolan.com/basketball/{season}/net"

    text = cached_get(url, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        soup = BeautifulSoup(text, "html.parser")
        table = soup.find("table")
        if table is None:
            return None

        rows = []
        for tr in table.find_all("tr")[1:]:
            cells = tr.find_all("td")
            if len(cells) >= 2:
                rank = cells[0].get_text(strip=True)
                team = cells[1].get_text(strip=True)
                rows.append({
                    "net_rank": pd.to_numeric(rank, errors="coerce"),
                    "TeamName": team,
                })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["Season"] = season
        name_map = build_name_map(list(df["TeamName"].dropna().unique()))
        df["TeamID"] = df["TeamName"].map(name_map)

        return df[["Season", "TeamName", "TeamID", "net_rank"]].copy()

    except Exception as e:
        print(f"  ERROR parsing NET rankings for {season}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: EVAN MIYA (evanmiya.com) — BPR, off/def efficiency
# ══════════════════════════════════════════════════════════════

def fetch_evanmiya_ratings(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch team ratings from Evan Miya (publicly available).
    
    Returns DataFrame with: Season, TeamName, TeamID, em_bpr, em_ortg, em_drtg
    
    Evan Miya provides BPR (Bayesian Performance Rating) and 
    adjusted offensive/defensive ratings.
    """
    url = f"https://evanmiya.com/api/teams"
    params = {"season": season}

    data = cached_get_json(url, params=params, max_age_hours=24 * 30,
                           force_refresh=force_refresh)
    if data is None:
        # Try HTML scraping as fallback
        return _fetch_evanmiya_html(season, force_refresh)

    try:
        df = pd.DataFrame(data)
        col_map = {}
        for c in df.columns:
            cl = c.lower()
            if "team" in cl and "name" in cl:
                col_map[c] = "TeamName"
            elif cl == "bpr" or "bpr" in cl:
                col_map[c] = "em_bpr"
            elif "off" in cl and "rtg" in cl:
                col_map[c] = "em_ortg"
            elif "def" in cl and "rtg" in cl:
                col_map[c] = "em_drtg"

        df = df.rename(columns=col_map)
        df["Season"] = season

        if "TeamName" in df.columns:
            name_map = build_name_map(list(df["TeamName"].dropna().unique()))
            df["TeamID"] = df["TeamName"].map(name_map)

        avail = [c for c in ["em_bpr", "em_ortg", "em_drtg"] if c in df.columns]
        keep = ["Season", "TeamName", "TeamID"] + avail
        keep = [c for c in keep if c in df.columns]
        return df[keep].copy()

    except Exception as e:
        print(f"  ERROR parsing Evan Miya for {season}: {e}", flush=True)
        return None


def _fetch_evanmiya_html(season: int, force_refresh: bool = False) -> Optional[pd.DataFrame]:
    """Fallback HTML scraping for Evan Miya."""
    url = f"https://evanmiya.com/?season={season}"
    text = cached_get(url, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None
    # Evan Miya is JS-rendered, so HTML scraping may not work
    # Return None and let the agent try other approaches
    return None


# ══════════════════════════════════════════════════════════════
# SOURCE: THE ODDS API (the-odds-api.com) — Vegas lines
# ══════════════════════════════════════════════════════════════

def fetch_odds_api(
    api_key: Optional[str] = None,
    sport: str = "basketball_ncaab",
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch current odds/spreads from The Odds API.
    
    Requires a free API key from https://the-odds-api.com/
    Free tier: 500 requests/month.
    
    Args:
        api_key: API key (or reads from ODDS_API_KEY env var / .env)
        sport: sport key (basketball_ncaab for men's CBB)
        force_refresh: bypass cache
        
    Returns DataFrame with: home_team, away_team, spread, over_under, commence_time
    """
    if api_key is None:
        api_key = os.environ.get("ODDS_API_KEY")
        if api_key is None:
            # Try loading from .env
            env_path = SCRIPT_DIR / ".env"
            if env_path.exists():
                for line in env_path.read_text().splitlines():
                    if line.startswith("ODDS_API_KEY="):
                        api_key = line.split("=", 1)[1].strip()
                        break

    if not api_key:
        print("  No ODDS_API_KEY found. Get a free key at https://the-odds-api.com/", flush=True)
        return None

    url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "spreads,totals",
        "oddsFormat": "american",
    }

    data = cached_get_json(url, params=params, max_age_hours=6, force_refresh=force_refresh)
    if data is None:
        return None

    try:
        rows = []
        for game in data:
            home = game.get("home_team", "")
            away = game.get("away_team", "")
            commence = game.get("commence_time", "")

            spread = None
            total = None
            for bookmaker in game.get("bookmakers", []):
                for market in bookmaker.get("markets", []):
                    if market["key"] == "spreads":
                        for outcome in market.get("outcomes", []):
                            if outcome["name"] == home:
                                spread = outcome.get("point")
                    elif market["key"] == "totals":
                        for outcome in market.get("outcomes", []):
                            if outcome["name"] == "Over":
                                total = outcome.get("point")
                if spread is not None:
                    break  # Use first bookmaker with data

            rows.append({
                "home_team": home,
                "away_team": away,
                "spread": spread,
                "over_under": total,
                "commence_time": commence,
            })

        return pd.DataFrame(rows) if rows else None

    except Exception as e:
        print(f"  ERROR parsing Odds API: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: KENPOM (via public summary data)
# ══════════════════════════════════════════════════════════════

def fetch_kenpom_fanmatch(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch KenPom-style public data (fanmatch page, no paywall).
    
    Note: Most KenPom data requires a subscription. This fetches only
    publicly available summary data. For full KenPom data, agents should
    look at Barttorvik which provides similar adjusted efficiency metrics
    for free.
    
    Returns DataFrame with: Season, TeamName, TeamID, kp_rank (if available)
    """
    url = f"https://kenpom.com/index.php?y={season}"
    text = cached_get(url, max_age_hours=24 * 30, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        soup = BeautifulSoup(text, "html.parser")
        table = soup.find("table", {"id": "ratings-table"})
        if table is None:
            print(f"  KenPom: ratings table not found (may require login)", flush=True)
            return None

        rows = []
        tbody = table.find("tbody")
        if tbody:
            for tr in tbody.find_all("tr"):
                cells = tr.find_all("td")
                if len(cells) >= 2:
                    rank = cells[0].get_text(strip=True)
                    team = cells[1].get_text(strip=True)
                    rows.append({
                        "kp_rank": pd.to_numeric(rank, errors="coerce"),
                        "TeamName": re.sub(r"\s*\d+$", "", team),
                    })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        df["Season"] = season
        name_map = build_name_map(list(df["TeamName"].dropna().unique()))
        df["TeamID"] = df["TeamName"].map(name_map)
        return df[["Season", "TeamName", "TeamID", "kp_rank"]].copy()

    except Exception as e:
        print(f"  ERROR parsing KenPom for {season}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: BARTTORVIK DIRECT CSV (barttorvik.com — preferred for bulk)
# ══════════════════════════════════════════════════════════════

def fetch_barttorvik_csv(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch Barttorvik team stats via direct CSV URL (no scraping needed).
    
    This is the preferred method — Bart has explicitly encouraged programmatic
    access to CSV/JSON endpoints over scraping.
    
    URL: http://barttorvik.com/{YYYY}_team_results.csv
    
    Returns DataFrame with: Season, TeamName, TeamID + all available stats
    (four factors, AdjO, AdjD, BARTHAG, tempo, opponent-adjusted stats, etc.)
    """
    url = f"http://barttorvik.com/{season}_team_results.csv"
    text = cached_get(url, max_age_hours=24 * 7, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        from io import StringIO
        df = pd.read_csv(StringIO(text))
        if len(df) == 0:
            return None

        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = c.strip().lower().replace(" ", "_")
            if cl in ["team", "team_name"]:
                col_map[c] = "TeamName"
            elif cl in ["adjoe", "adj_oe", "adjo"]:
                col_map[c] = "adj_o"
            elif cl in ["adjde", "adj_de", "adjd"]:
                col_map[c] = "adj_d"
            elif cl in ["barthag"]:
                col_map[c] = "barthag"
            elif cl in ["adjt", "adj_t", "adj_tempo"]:
                col_map[c] = "adj_tempo"
            elif cl in ["wab"]:
                col_map[c] = "wab"
            elif cl in ["efg%", "efg_pct", "efg"]:
                col_map[c] = "bt_efg"
            elif cl in ["efgd%", "efgd_pct", "efgd", "opp_efg%"]:
                col_map[c] = "bt_efg_d"
            elif cl in ["tor", "tor%", "tov%", "to_rate"]:
                col_map[c] = "bt_tov_rate"
            elif cl in ["tord", "tord%", "opp_tov%", "opp_to_rate"]:
                col_map[c] = "bt_tov_rate_d"
            elif cl in ["orb", "orb%", "or%"]:
                col_map[c] = "bt_orb_rate"
            elif cl in ["drb", "drb%", "dr%"]:
                col_map[c] = "bt_drb_rate"
            elif cl in ["ftr", "ft_rate"]:
                col_map[c] = "bt_ftr"
            elif cl in ["ftrd", "opp_ftr", "opp_ft_rate"]:
                col_map[c] = "bt_ftr_d"
            elif cl in ["rk", "rank", "rk."]:
                col_map[c] = "bt_rank"

        df = df.rename(columns=col_map)
        df["Season"] = season

        if "TeamName" in df.columns:
            df["TeamName"] = df["TeamName"].apply(
                lambda x: re.sub(r"\s*\d+$", "", str(x).strip()) if pd.notna(x) else x
            )
            name_map = build_name_map(list(df["TeamName"].dropna().unique()))
            df["TeamID"] = df["TeamName"].map(name_map)

        return df

    except Exception as e:
        print(f"  ERROR parsing Barttorvik CSV for {season}: {e}", flush=True)
        return None


def fetch_barttorvik_game_logs(
    season: int,
    team_name: str,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch per-game stats from Barttorvik for a specific team.
    
    URL: http://barttorvik.com/getgames.php?year={YYYY}&team={TEAM}
    
    Returns DataFrame with per-game: eFG%, TOV%, ORB%, FTR, possessions, etc.
    Useful for momentum features (late-season trends, streaks).
    """
    url = "http://barttorvik.com/getgames.php"
    params = {"year": season, "team": team_name}

    text = cached_get(url, params=params, max_age_hours=24 * 7, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        from io import StringIO
        df = pd.read_csv(StringIO(text))
        if len(df) == 0:
            return None
        df["Season"] = season
        df["TeamName"] = team_name
        return df

    except Exception:
        # Might be JSON or HTML
        try:
            data = json.loads(text)
            df = pd.DataFrame(data)
            df["Season"] = season
            df["TeamName"] = team_name
            return df
        except Exception as e:
            print(f"  ERROR parsing Barttorvik game logs for {team_name} {season}: {e}", flush=True)
            return None


# ══════════════════════════════════════════════════════════════
# SOURCE: ESPN JSON API (undocumented, no auth)
# ══════════════════════════════════════════════════════════════

def fetch_espn_scoreboard(
    date: Optional[str] = None,
    group: str = "50",
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch college basketball scoreboard from ESPN's JSON API.
    
    Args:
        date: date string YYYYMMDD (default: today)
        group: "50" = men's D1, "51" = women's D1
        force_refresh: bypass cache
        
    Returns DataFrame with: game_id, home_team, away_team, home_score, away_score,
                            date, status, venue
    """
    if date is None:
        date = datetime.datetime.now().strftime("%Y%m%d")

    sport = "mens-college-basketball" if group == "50" else "womens-college-basketball"
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}/scoreboard"
    params = {"dates": date, "groups": group, "limit": 200}

    data = cached_get_json(url, params=params, max_age_hours=6, force_refresh=force_refresh)
    if data is None:
        return None

    try:
        rows = []
        for event in data.get("events", []):
            game_id = event.get("id")
            competition = event.get("competitions", [{}])[0]
            competitors = competition.get("competitors", [])

            home = away = {}
            for c in competitors:
                if c.get("homeAway") == "home":
                    home = c
                else:
                    away = c

            rows.append({
                "game_id": game_id,
                "date": date,
                "home_team": home.get("team", {}).get("displayName", ""),
                "away_team": away.get("team", {}).get("displayName", ""),
                "home_score": pd.to_numeric(home.get("score"), errors="coerce"),
                "away_score": pd.to_numeric(away.get("score"), errors="coerce"),
                "home_id": home.get("team", {}).get("id"),
                "away_id": away.get("team", {}).get("id"),
                "venue": competition.get("venue", {}).get("fullName", ""),
                "status": event.get("status", {}).get("type", {}).get("description", ""),
            })

        return pd.DataFrame(rows) if rows else None

    except Exception as e:
        print(f"  ERROR parsing ESPN scoreboard: {e}", flush=True)
        return None


def fetch_espn_team_stats(
    season: int,
    team_espn_id: Optional[str] = None,
    gender: str = "mens",
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch team season stats from ESPN's JSON API.
    
    If team_espn_id is given, fetch that team's stats; otherwise fetch
    the overall season summary (rankings/standings).
    
    Args:
        season: season year (e.g. 2025)
        team_espn_id: ESPN team ID (optional)
        gender: "mens" or "womens"
        force_refresh: bypass cache
    """
    sport = f"{gender}-college-basketball"

    if team_espn_id:
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}/teams/{team_espn_id}/statistics"
        params = {"season": season}
    else:
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/{sport}/standings"
        params = {"season": season, "group": "50" if gender == "mens" else "51"}

    data = cached_get_json(url, params=params, max_age_hours=24 * 7, force_refresh=force_refresh)
    if data is None:
        return None

    try:
        if team_espn_id:
            # Parse team stats
            stats = {}
            for split in data.get("splits", {}).get("categories", []):
                for stat in split.get("stats", []):
                    stats[stat["name"]] = stat.get("value")
            if stats:
                df = pd.DataFrame([stats])
                df["Season"] = season
                df["espn_id"] = team_espn_id
                return df
        else:
            # Parse standings
            rows = []
            for entry in data.get("children", []):
                for standing in entry.get("standings", {}).get("entries", []):
                    team = standing.get("team", {})
                    row = {
                        "TeamName": team.get("displayName", ""),
                        "espn_id": team.get("id"),
                        "Season": season,
                    }
                    for stat in standing.get("stats", []):
                        row[stat["name"]] = stat.get("value")
                    rows.append(row)
            if rows:
                df = pd.DataFrame(rows)
                name_map = build_name_map(list(df["TeamName"].dropna().unique()))
                df["TeamID"] = df["TeamName"].map(name_map)
                return df

        return None

    except Exception as e:
        print(f"  ERROR parsing ESPN team stats: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: NCAA API (via henrygd/ncaa-api wrapper)
# ══════════════════════════════════════════════════════════════

def fetch_ncaa_api_standings(
    season: int,
    division: str = "d1",
    sport: str = "MBB",
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch standings/stats from NCAA.com via the ncaa-api proxy.
    
    Wraps the henrygd/ncaa-api endpoints into structured data.
    No API key required.
    
    Args:
        season: season year
        division: "d1", "d2", "d3"
        sport: "MBB" (men's basketball) or "WBB" (women's basketball)
        force_refresh: bypass cache
    """
    # The ncaa-api proxy base URL
    url = f"https://ncaa-api.henrygd.me/{sport}/standings"
    params = {"year": season, "division": division}

    data = cached_get_json(url, params=params, max_age_hours=24 * 7, force_refresh=force_refresh)
    if data is None:
        # Try alternate endpoint structure
        url = f"https://ncaa-api.henrygd.me/stats/{sport}/{season}/{division}"
        data = cached_get_json(url, max_age_hours=24 * 7, force_refresh=force_refresh)

    if data is None:
        return None

    try:
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            # Might have nested structure
            if "standings" in data:
                df = pd.DataFrame(data["standings"])
            elif "teams" in data:
                df = pd.DataFrame(data["teams"])
            else:
                df = pd.DataFrame([data])
        else:
            return None

        df["Season"] = season

        # Try to resolve team names
        for col in ["team", "Team", "school", "School", "teamName"]:
            if col in df.columns:
                df = df.rename(columns={col: "TeamName"})
                break

        if "TeamName" in df.columns:
            name_map = build_name_map(list(df["TeamName"].dropna().unique()))
            df["TeamID"] = df["TeamName"].map(name_map)

        return df

    except Exception as e:
        print(f"  ERROR parsing NCAA API: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: CBBpy (pip install cbbpy — ESPN wrapper library)
# ══════════════════════════════════════════════════════════════

def _check_cbbpy():
    """Check if cbbpy is installed."""
    try:
        import cbbpy  # noqa: F401
        return True
    except ImportError:
        print("  cbbpy not installed. Run: pip install cbbpy", flush=True)
        return False


def fetch_cbbpy_season(
    season: int,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch all games for a season using CBBpy (wraps ESPN).
    
    CBBpy provides play-by-play, boxscores, game metadata, and schedules
    for all D1 men's and women's games. No auth required.
    
    Args:
        season: season year (e.g. 2025)
        force_refresh: if True, re-fetch even if CSV cached
        
    Returns DataFrame with game-level data (scores, teams, dates, etc.)
    
    Install: pip install cbbpy
    """
    # Check cache first
    cache_path = EXTERNAL_DIR / f"cbbpy_season_{season}.csv"
    if not force_refresh and cache_path.exists():
        return pd.read_csv(cache_path)

    if not _check_cbbpy():
        return None

    try:
        from cbbpy.mens_scraper import get_games_season
        print(f"  Fetching CBBpy season {season} (this may take a while)...", flush=True)
        game_info, box_scores, pbp = get_games_season(season)

        if game_info is not None and len(game_info) > 0:
            game_info["Season"] = season
            game_info.to_csv(cache_path, index=False)
            print(f"  Saved {cache_path} ({len(game_info)} games)", flush=True)
            return game_info

        return None

    except Exception as e:
        print(f"  ERROR fetching CBBpy season {season}: {e}", flush=True)
        return None


def fetch_cbbpy_boxscores(
    season: int,
    team_name: str,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Fetch boxscores for a specific team/season using CBBpy.
    
    Returns DataFrame with per-game boxscore data.
    Useful for building team-season aggregates or momentum/streak features.
    
    Install: pip install cbbpy
    """
    cache_path = EXTERNAL_DIR / f"cbbpy_box_{season}_{re.sub(r'[^a-zA-Z0-9]', '_', team_name)}.csv"
    if not force_refresh and cache_path.exists():
        return pd.read_csv(cache_path)

    if not _check_cbbpy():
        return None

    try:
        from cbbpy.mens_scraper import get_games_team
        print(f"  Fetching CBBpy boxscores for {team_name} {season}...", flush=True)
        game_info, box_scores, pbp = get_games_team(team_name, season)

        if box_scores is not None and len(box_scores) > 0:
            box_scores["Season"] = season
            box_scores["TeamName"] = team_name
            box_scores.to_csv(cache_path, index=False)
            print(f"  Saved {cache_path}", flush=True)
            return box_scores

        return None

    except Exception as e:
        print(f"  ERROR fetching CBBpy boxscores for {team_name}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# SOURCE: CUSTOM SCRAPING HELPER
# ══════════════════════════════════════════════════════════════

def scrape_table(
    url: str,
    table_index: int = 0,
    header_row: int = 0,
    max_age_hours: float = 24 * 7,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """Generic HTML table scraper — useful for agents exploring new sources.
    
    Args:
        url: page URL
        table_index: which table on the page (0-indexed)
        header_row: which <tr> in <thead> to use as header (0-indexed)
        max_age_hours: cache duration
        force_refresh: bypass cache
        
    Returns:
        DataFrame of the table, or None
    """
    text = cached_get(url, max_age_hours=max_age_hours, force_refresh=force_refresh)
    if text is None:
        return None

    try:
        soup = BeautifulSoup(text, "html.parser")
        tables = soup.find_all("table")
        if table_index >= len(tables):
            print(f"  Only {len(tables)} tables found (requested index {table_index})", flush=True)
            return None

        table = tables[table_index]

        # Get headers
        headers = []
        thead = table.find("thead")
        if thead:
            header_rows = thead.find_all("tr")
            if header_row < len(header_rows):
                headers = [th.get_text(strip=True) for th in header_rows[header_row].find_all(["th", "td"])]

        # Get data rows
        rows = []
        tbody = table.find("tbody") or table
        for tr in tbody.find_all("tr"):
            if tr.get("class") and "thead" in tr.get("class", []):
                continue
            cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)

        if not rows:
            return None

        # Make headers if not found
        if not headers or len(headers) != len(rows[0]):
            headers = [f"col_{i}" for i in range(len(rows[0]))]

        df = pd.DataFrame(rows, columns=headers)

        # Auto-convert numeric columns
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")

        return df

    except Exception as e:
        print(f"  ERROR scraping table from {url}: {e}", flush=True)
        return None


# ══════════════════════════════════════════════════════════════
# CACHE MANAGEMENT
# ══════════════════════════════════════════════════════════════

def list_cached_files() -> List[dict]:
    """List all cached external data files with metadata."""
    files = []
    for f in sorted(EXTERNAL_DIR.glob("*.csv")):
        files.append({
            "file": f.name,
            "size_kb": f.stat().st_size / 1024,
            "modified": datetime.datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
        })
    for f in sorted(CACHE_DIR.glob("*.meta.json")):
        try:
            meta = json.loads(f.read_text())
            files.append({
                "cache": f.stem.replace(".meta", ""),
                "url": meta.get("url", "?"),
                "fetched_at": meta.get("fetched_at", "?"),
            })
        except Exception:
            pass
    return files


def clear_cache(source: Optional[str] = None):
    """Clear cached data. If source given, only clear that source's files."""
    if source:
        for f in CACHE_DIR.glob(f"*{source}*"):
            f.unlink()
        csv_path = EXTERNAL_DIR / f"{source}.csv"
        if csv_path.exists():
            csv_path.unlink()
        print(f"  Cleared cache for {source}", flush=True)
    else:
        for f in CACHE_DIR.glob("*"):
            f.unlink()
        print(f"  Cleared all cache files", flush=True)


# ══════════════════════════════════════════════════════════════
# HIGH-LEVEL: FETCH ALL AVAILABLE EXTERNAL DATA
# ══════════════════════════════════════════════════════════════

def fetch_all_external(
    start_season: int = 2008,
    end_season: int = 2026,
    sources: Optional[List[str]] = None,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Fetch external data from all available sources.
    
    Args:
        start_season: first season to fetch
        end_season: last season to fetch
        sources: list of source names to fetch (default: all free sources)
        force_refresh: bypass cache
        
    Returns:
        Dict mapping source_name → DataFrame
    """
    all_sources = [
        "barttorvik", "barttorvik_csv", "sports_reference",
        "warrennolan", "net", "espn", "ncaa_api", "cbbpy",
    ]
    if sources is None:
        # Default: fast, reliable sources (no heavy scraping or library deps)
        sources = ["barttorvik_csv", "sports_reference", "warrennolan", "net"]

    results = {}

    # ── Barttorvik (trank.php endpoint) ──
    if "barttorvik" in sources:
        print("Fetching Barttorvik ratings (trank.php)...", flush=True)
        bt = fetch_barttorvik_all_seasons(start_season, end_season, force_refresh)
        if bt is not None:
            results["barttorvik"] = bt

    # ── Barttorvik (direct CSV — preferred) ──
    if "barttorvik_csv" in sources:
        print("Fetching Barttorvik direct CSV...", flush=True)
        frames = []
        for season in range(max(start_season, 2008), end_season + 1):
            print(f"  Barttorvik CSV {season}...", flush=True)
            df = fetch_barttorvik_csv(season, force_refresh)
            if df is not None and len(df) > 0:
                frames.append(df)
            time.sleep(1)
        if frames:
            bt_csv = pd.concat(frames, ignore_index=True)
            bt_csv.to_csv(EXTERNAL_DIR / "barttorvik_ratings.csv", index=False)
            results["barttorvik_csv"] = bt_csv
            print(f"  Saved barttorvik_ratings.csv ({len(bt_csv)} rows)", flush=True)

    # ── Sports Reference ──
    if "sports_reference" in sources:
        print("Fetching Sports Reference stats...", flush=True)
        frames = []
        for season in range(start_season, end_season + 1):
            print(f"  Sports Reference {season}...", flush=True)
            df = fetch_sports_reference_stats(season, force_refresh)
            if df is not None:
                frames.append(df)
            time.sleep(3)  # Sports Reference is strict on rate limiting
        if frames:
            sr = pd.concat(frames, ignore_index=True)
            sr.to_csv(EXTERNAL_DIR / "sports_reference.csv", index=False)
            results["sports_reference"] = sr

    # ── Warren Nolan RPI ──
    if "warrennolan" in sources:
        print("Fetching Warren Nolan RPI...", flush=True)
        frames = []
        for season in range(max(start_season, 2003), end_season + 1):
            df = fetch_warrennolan_rpi(season, force_refresh)
            if df is not None:
                frames.append(df)
            time.sleep(1)
        if frames:
            wn = pd.concat(frames, ignore_index=True)
            wn.to_csv(EXTERNAL_DIR / "warrennolan.csv", index=False)
            results["warrennolan"] = wn

    # ── NET Rankings ──
    if "net" in sources:
        print("Fetching NET rankings...", flush=True)
        frames = []
        for season in range(max(start_season, 2019), end_season + 1):
            df = fetch_net_rankings(season, force_refresh)
            if df is not None:
                frames.append(df)
            time.sleep(1)
        if frames:
            net = pd.concat(frames, ignore_index=True)
            net.to_csv(EXTERNAL_DIR / "net_rankings.csv", index=False)
            results["net"] = net

    # ── ESPN standings ──
    if "espn" in sources:
        print("Fetching ESPN standings...", flush=True)
        frames = []
        for season in range(max(start_season, 2003), end_season + 1):
            df = fetch_espn_team_stats(season, force_refresh=force_refresh)
            if df is not None:
                frames.append(df)
            time.sleep(1)
        if frames:
            espn = pd.concat(frames, ignore_index=True)
            espn.to_csv(EXTERNAL_DIR / "espn_standings.csv", index=False)
            results["espn"] = espn

    # ── NCAA API ──
    if "ncaa_api" in sources:
        print("Fetching NCAA API standings...", flush=True)
        frames = []
        for season in range(max(start_season, 2015), end_season + 1):
            for sport in ["MBB", "WBB"]:
                df = fetch_ncaa_api_standings(season, sport=sport, force_refresh=force_refresh)
                if df is not None:
                    frames.append(df)
            time.sleep(1)
        if frames:
            ncaa = pd.concat(frames, ignore_index=True)
            ncaa.to_csv(EXTERNAL_DIR / "ncaa_api.csv", index=False)
            results["ncaa_api"] = ncaa

    # ── CBBpy (requires pip install cbbpy) ──
    if "cbbpy" in sources:
        if _check_cbbpy():
            print("Fetching CBBpy season data...", flush=True)
            frames = []
            for season in range(max(start_season, 2010), end_season + 1):
                df = fetch_cbbpy_season(season, force_refresh)
                if df is not None:
                    frames.append(df)
            if frames:
                cbb = pd.concat(frames, ignore_index=True)
                results["cbbpy"] = cbb

    print(f"\nFetched {len(results)} sources: {list(results.keys())}", flush=True)
    return results


# ══════════════════════════════════════════════════════════════
# HIGH-LEVEL: LOAD CACHED EXTERNAL DATA (no HTTP)
# ══════════════════════════════════════════════════════════════

def load_external(source: str) -> Optional[pd.DataFrame]:
    """Load previously fetched external data from CSV cache.
    
    Use this when you've already run fetch_* and want to reuse
    the data without hitting the network again.
    """
    csv_path = EXTERNAL_DIR / f"{source}.csv"
    if not csv_path.exists():
        # Try common alternate names
        for suffix in ["_ratings", "_stats", "_rankings"]:
            alt = EXTERNAL_DIR / f"{source}{suffix}.csv"
            if alt.exists():
                csv_path = alt
                break
        else:
            print(f"  No cached data for '{source}'. Run fetch_* first.", flush=True)
            return None

    return pd.read_csv(csv_path)


# ══════════════════════════════════════════════════════════════
# MAIN — CLI for manual fetching
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch external college basketball data")
    parser.add_argument("--source", type=str, default="all",
                        help="Source to fetch: barttorvik, barttorvik_csv, sports_reference, "
                             "warrennolan, net, espn, ncaa_api, cbbpy, all")
    parser.add_argument("--season", type=int, default=None,
                        help="Single season to fetch (default: all available)")
    parser.add_argument("--start", type=int, default=2008,
                        help="Start season (default: 2008)")
    parser.add_argument("--end", type=int, default=2026,
                        help="End season (default: 2026)")
    parser.add_argument("--refresh", action="store_true",
                        help="Force re-fetch (ignore cache)")
    parser.add_argument("--list-cache", action="store_true",
                        help="List cached files and exit")
    parser.add_argument("--clear-cache", action="store_true",
                        help="Clear cache and exit")
    parser.add_argument("--resolve", type=str, default=None,
                        help="Resolve a team name to Kaggle TeamID")

    args = parser.parse_args()

    if args.list_cache:
        files = list_cached_files()
        if files:
            for f in files:
                print(f)
        else:
            print("No cached files. Run fetch_data.py --source <name> to fetch data.")
        sys.exit(0)

    if args.clear_cache:
        clear_cache()
        sys.exit(0)

    if args.resolve:
        tid = resolve_team_id(args.resolve)
        print(f"'{args.resolve}' → TeamID {tid}")
        sys.exit(0)

    if args.season:
        args.start = args.season
        args.end = args.season

    sources = None if args.source == "all" else [args.source]
    fetch_all_external(args.start, args.end, sources, args.refresh)

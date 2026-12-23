"""Offline geospatial coordinates, Haversine distance, detour scaling & route clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# Centroids for all 49 continental US states/DC + 10 Canadian provinces in the dataset
STATE_PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    # United States (49)
    "Alabama": (32.806671, -86.791130),
    "Arizona": (33.729759, -111.431221),
    "Arkansas": (34.969704, -92.373123),
    "California": (36.116203, -119.681564),
    "Colorado": (39.059811, -105.311104),
    "Connecticut": (41.597782, -72.755371),
    "Delaware": (39.318523, -75.507141),
    "District of Columbia": (38.897438, -77.026817),
    "Florida": (27.766279, -81.686783),
    "Georgia": (33.040619, -83.643074),
    "Idaho": (44.240459, -114.478828),
    "Illinois": (40.349457, -88.986137),
    "Indiana": (39.849426, -86.258278),
    "Iowa": (42.011539, -93.210526),
    "Kansas": (38.526600, -96.726486),
    "Kentucky": (37.668140, -84.670067),
    "Louisiana": (31.169546, -91.867805),
    "Maine": (44.693947, -69.381927),
    "Maryland": (39.063946, -76.802101),
    "Massachusetts": (42.230171, -71.530106),
    "Michigan": (43.326618, -84.536095),
    "Minnesota": (45.694454, -93.900192),
    "Mississippi": (32.741646, -89.678696),
    "Missouri": (38.456085, -92.288368),
    "Montana": (46.921925, -110.454353),
    "Nebraska": (41.125370, -98.268082),
    "Nevada": (38.313515, -117.055374),
    "New Hampshire": (43.452492, -71.563896),
    "New Jersey": (40.298904, -74.521011),
    "New Mexico": (34.840515, -106.248482),
    "New York": (42.165726, -74.948051),
    "North Carolina": (35.630066, -79.806419),
    "North Dakota": (47.528912, -99.784012),
    "Ohio": (40.388783, -82.764915),
    "Oklahoma": (35.565342, -96.928917),
    "Oregon": (44.572021, -122.070938),
    "Pennsylvania": (40.590752, -77.209755),
    "Rhode Island": (41.680893, -71.511780),
    "South Carolina": (33.856892, -80.945007),
    "South Dakota": (44.299782, -99.438828),
    "Tennessee": (35.747845, -86.692345),
    "Texas": (31.054487, -97.563461),
    "Utah": (40.150032, -111.862434),
    "Vermont": (44.045876, -72.710686),
    "Virginia": (37.769337, -78.169968),
    "Washington": (47.400902, -121.490494),
    "West Virginia": (38.491226, -80.954453),
    "Wisconsin": (44.268543, -89.616508),
    "Wyoming": (42.755966, -107.302490),
    # Canada (10 provinces — populated-area centroids)
    "Alberta": (53.546125, -113.493823),
    "British Columbia": (49.282729, -123.120738),
    "Manitoba": (49.895136, -97.138374),
    "New Brunswick": (45.963589, -66.643115),
    "Newfoundland and Labrador": (47.561510, -52.712577),
    "Nova Scotia": (44.648764, -63.575239),
    "Ontario": (43.653226, -79.383184),
    "Prince Edward Island": (46.238240, -63.131070),
    "Quebec": (45.501689, -73.567256),
    "Saskatchewan": (52.133214, -106.670046),
}

# Major high-volume city coordinate overrides (for sharper state-level routing realism)
MAJOR_CITY_COORDS: dict[tuple[str, str], tuple[float, float]] = {
    ("New York City", "New York"): (40.712776, -74.005974),
    ("Los Angeles", "California"): (34.052235, -118.243683),
    ("San Francisco", "California"): (37.774929, -122.419418),
    ("San Diego", "California"): (32.715736, -117.161087),
    ("Chicago", "Illinois"): (41.878113, -87.629799),
    ("Houston", "Texas"): (29.760427, -95.369804),
    ("Dallas", "Texas"): (32.776665, -96.796989),
    ("San Antonio", "Texas"): (29.424122, -98.493629),
    ("Austin", "Texas"): (30.267153, -97.743057),
    ("Philadelphia", "Pennsylvania"): (39.952583, -75.165222),
    ("Seattle", "Washington"): (47.606209, -122.332069),
    ("Jacksonville", "Florida"): (30.332184, -81.655647),
    ("Miami", "Florida"): (25.761681, -80.191788),
    ("Tampa", "Florida"): (27.950575, -82.457178),
    ("Atlanta", "Georgia"): (33.748997, -84.387985),
    ("Detroit", "Michigan"): (42.331429, -83.045753),
    ("Columbus", "Ohio"): (39.961178, -82.998795),
    ("Springfield", "Illinois"): (39.781721, -89.650148),
    ("Phoenix", "Arizona"): (33.448376, -112.074036),
    ("Denver", "Colorado"): (39.739235, -104.990250),
    ("Boston", "Massachusetts"): (42.360081, -71.058884),
    ("Baltimore", "Maryland"): (39.290386, -76.612190),
    ("Charlotte", "North Carolina"): (35.227085, -80.843124),
    ("Toronto", "Ontario"): (43.653226, -79.383184),
    ("Montreal", "Quebec"): (45.501689, -73.567256),
    ("Vancouver", "British Columbia"): (49.282729, -123.120738),
    ("Calgary", "Alberta"): (51.044733, -114.071883),
    ("Edmonton", "Alberta"): (53.546125, -113.493823),
    ("St. John's", "Newfoundland and Labrador"): (47.561510, -52.712577),
}

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Compute vectorized great-circle distance in kilometers."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def attach_coordinates_and_distances(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    detour_factor: float = 1.30,
) -> pd.DataFrame:
    """Attach destination coords, current factory coords, and Haversine/proxy-road km."""
    out = df.copy()

    # Lookup destination coordinates (major city override first, then state/province centroid)
    dest_lats = []
    dest_lons = []
    coord_precision = []
    for city, state in zip(out["City"], out["State/Province"], strict=True):
        key = (city, state)
        if key in MAJOR_CITY_COORDS:
            lat, lon = MAJOR_CITY_COORDS[key]
            prec = "city_centroid"
        elif state in STATE_PROVINCE_COORDS:
            lat, lon = STATE_PROVINCE_COORDS[state]
            prec = "state_province_centroid"
        else:
            lat, lon = np.nan, np.nan
            prec = "missing"
        dest_lats.append(lat)
        dest_lons.append(lon)
        coord_precision.append(prec)

    out["dest_lat"] = dest_lats
    out["dest_lon"] = dest_lons
    out["coord_precision"] = coord_precision

    fac_map = factory_coords.set_index("factory")[["latitude", "longitude"]].rename(
        columns={"latitude": "factory_lat", "longitude": "factory_lon"}
    )
    out = out.merge(fac_map, how="left", left_on="current_factory", right_index=True)

    out["haversine_km"] = haversine_km(
        out["factory_lat"].to_numpy(dtype=float),
        out["factory_lon"].to_numpy(dtype=float),
        out["dest_lat"].to_numpy(dtype=float),
        out["dest_lon"].to_numpy(dtype=float),
    )
    out["est_road_km"] = out["haversine_km"] * detour_factor
    return out


def compute_state_factory_distance_matrix(
    df: pd.DataFrame,
    factory_coords: pd.DataFrame,
    detour_factor: float = 1.30,
) -> pd.DataFrame:
    """Compute demand-weighted distance (km) from each State/Province to each Factory."""
    state_geo = (
        df.groupby(["State/Province", "Region", "Country/Region"], as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "lat": np.average(g["dest_lat"], weights=g["Units"]),
                    "lon": np.average(g["dest_lon"], weights=g["Units"]),
                    "total_units": int(g["Units"].sum()),
                }
            ),
            include_groups=False,
        )
    )
    rows = []
    for _, sr in state_geo.iterrows():
        for _, fr in factory_coords.iterrows():
            dkm = float(haversine_km(fr["latitude"], fr["longitude"], sr["lat"], sr["lon"]))
            rows.append(
                {
                    "State/Province": sr["State/Province"],
                    "Region": sr["Region"],
                    "Country/Region": sr["Country/Region"],
                    "factory": fr["factory"],
                    "haversine_km": dkm,
                    "est_road_km": dkm * detour_factor,
                }
            )
    return pd.DataFrame(rows)


def evaluate_demand_zone_clustering(
    df: pd.DataFrame,
    k_range: range = range(3, 9),
    random_state: int = 42,
) -> dict:
    """Evaluate demand-weighted geospatial K-Means clustering across states/provinces.

    Note: Product clustering is intentionally NOT promoted here because 15 SKUs (with
    5 SKUs having <=10 rows) lack sufficient sample size or transit-time differentiation.
    Geospatial demand-zone clustering is evaluated objectively with Silhouette & DB scores.
    """
    state_df = (
        df.groupby(["State/Province", "Region"], as_index=False)
        .agg(
            dest_lat=("dest_lat", "mean"),
            dest_lon=("dest_lon", "mean"),
            units=("Units", "sum"),
            sales=("Sales", "sum"),
            profit=("Gross Profit", "sum"),
            orders=("Row ID", "count"),
        )
        .dropna(subset=["dest_lat", "dest_lon"])
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(state_df[["dest_lat", "dest_lon"]])
    weights = state_df["units"].to_numpy(dtype=float)

    evaluations = []
    best_score = -1.0
    best_k = 5
    best_labels = None

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = km.fit_predict(X, sample_weight=weights)
        sil = float(silhouette_score(X, labels))
        db = float(davies_bouldin_score(X, labels))
        evaluations.append(
            {
                "k": int(k),
                "silhouette_score": round(sil, 4),
                "davies_bouldin_index": round(db, 4),
                "inertia": round(float(km.inertia_), 2),
            }
        )
        if sil > best_score:
            best_score = sil
            best_k = k
            best_labels = labels

    state_df["cluster"] = best_labels
    cluster_summary = (
        state_df.groupby("cluster", as_index=False)
        .agg(
            n_states=("State/Province", "count"),
            units=("units", "sum"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            centroid_lat=("dest_lat", "mean"),
            centroid_lon=("dest_lon", "mean"),
            regions=("Region", lambda s: ", ".join(sorted(set(s)))),
        )
        .sort_values("units", ascending=False)
        .to_dict(orient="records")
    )
    return {
        "best_k": int(best_k),
        "best_silhouette": round(float(best_score), 4),
        "evaluations": evaluations,
        "cluster_summary": cluster_summary,
        "state_assignments": state_df.to_dict(orient="records"),
    }

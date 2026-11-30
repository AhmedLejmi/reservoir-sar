import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import geopandas as gpd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "reservoirs.yaml"


def main():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        reservoir = yaml.safe_load(file)["reservoirs"]["shasta"]

    area = reservoir["area_of_interest"]
    source = area["source"]
    west, south, east, north = source["query_bbox"]
    params = {
        "where": f"GNIS_NAME='{source['feature_name']}'",
        "geometry": f"{west},{south},{east},{north}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "GNIS_NAME,FTYPE,FCODE,AREASQKM",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
    }
    url = f"{source['service_url']}/{source['layer_id']}/query?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "reservoir-sar/0.1"})

    with urlopen(request, timeout=60) as response:
        payload = json.load(response)

    if "error" in payload:
        raise RuntimeError(f"USGS boundary query failed: {payload['error']}")
    features = payload.get("features", [])
    if not features:
        raise RuntimeError(
            "The USGS query returned no Shasta Lake waterbody features. "
            "Check the source layer and query bounds."
        )

    waterbodies = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    if waterbodies.empty or waterbodies.geometry.is_empty.any():
        raise RuntimeError("The USGS response contained no usable waterbody geometries.")

    waterbody_union = waterbodies.to_crs("EPSG:32610").dissolve()
    buffered_geometry = waterbody_union.geometry.iloc[0].buffer(area["buffer_m"])
    result = gpd.GeoDataFrame(
        [
            {
                "reservoir_id": "shasta",
                "name": reservoir["name"],
                "boundary_source": source["name"],
                "source_feature_count": len(waterbodies),
                "buffer_m": area["buffer_m"],
            }
        ],
        geometry=[buffered_geometry],
        crs="EPSG:32610",
    ).to_crs("EPSG:4326")

    output_path = ROOT / area["output"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_file(output_path, driver="GeoJSON", index=False)
    print(f"Wrote {output_path.relative_to(ROOT)} from {len(waterbodies)} USGS features.")
    print(f"Buffered the dissolved waterbody outline by {area['buffer_m']} metres.")


if __name__ == "__main__":
    main()

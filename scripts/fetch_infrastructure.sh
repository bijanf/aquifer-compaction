#!/usr/bin/env bash
# Fetch critical-infrastructure datasets for the committed-subsidence
# exposure analysis (Fig 11 panel C).
#
# Datasets (all public, permissive licences):
#   1. WRI Global Power Plant Database v1.3.0 (CSV, ~5 MB)
#   2. GRanD v1.3 (Global Reservoir and Dam Database) - shapefile (~40 MB)
#   3. GHS-POP 2020 30-arcsec (GeoTIFF, ~200 MB)
#   4. NGA World Port Index (WPI shapefile, ~5 MB)
#
# GRanD is distributed by Columbia SEDAC and requires Earthdata Login for
# bulk access; the shapefile itself is available directly from a public
# mirror at GlobalDamWatch.  Fallback is the OpenStreetMap-derived GOODD
# dataset (public domain) if the primary fails.
set -euo pipefail

CACHE="${MR_GWASSER_DATA:-./data}"
INFRA="$CACHE/infrastructure"
mkdir -p "$INFRA"
cd "$INFRA"

echo "=== Fetching infrastructure datasets into $INFRA ==="

# ---------------------------------------------------------------------------
# 1. WRI Global Power Plant Database v1.3.0
# ---------------------------------------------------------------------------
if [[ ! -s gppd.zip ]]; then
  echo "[1/4] WRI Global Power Plant Database..."
  curl -fLsS -o gppd.zip \
    "https://wri-dataportal-prod.s3.amazonaws.com/manual/global_power_plant_database_v_1_3.zip"
fi
if [[ ! -s gppd/global_power_plant_database.csv ]]; then
  mkdir -p gppd
  unzip -o -q gppd.zip -d gppd/
fi
wc -l gppd/global_power_plant_database.csv

# ---------------------------------------------------------------------------
# 2. GRanD v1.3 (or fallback to GOODD)
# ---------------------------------------------------------------------------
# GRanD v1.3 primary mirror (GlobalDamWatch maintained).  If that fails,
# try GOODD (Global georeferenced database of dams) as a fallback.
if [[ ! -s grand/GRanD_dams_v1_3.shp && ! -s goodd/GOOD2_dams.shp ]]; then
  echo "[2/4] GRanD v1.3..."
  mkdir -p grand
  # Try multiple mirrors; first non-empty response wins.
  set +e
  curl -fLsS --max-time 60 -o grand.zip \
    "https://globaldamwatch.org/wp-content/uploads/2022/09/GRanD_Version_1_3.zip"
  if [[ ! -s grand.zip ]]; then
    curl -fLsS --max-time 60 -o grand.zip \
      "https://zenodo.org/record/5974892/files/GRanD_Version_1_3.zip"
  fi
  set -e
  if [[ -s grand.zip ]]; then
    unzip -o -q grand.zip -d grand/ || true
    # flatten the nested dir typically present
    find grand -name 'GRanD_dams_v1_3.shp' -exec dirname {} \; | head -1 > /tmp/grand_dir
    if [[ -s /tmp/grand_dir ]]; then
      GDIR=$(cat /tmp/grand_dir)
      mv "$GDIR"/GRanD_dams_v1_3.* grand/ 2>/dev/null || true
    fi
  else
    echo "   GRanD primary mirrors failed; falling back to GOODD."
    mkdir -p goodd
    curl -fLsS --max-time 60 -o goodd.zip \
      "https://zenodo.org/record/4335678/files/GOOD2.zip" || true
    if [[ -s goodd.zip ]]; then
      unzip -o -q goodd.zip -d goodd/ || true
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 3. GHS-POP 2020 30 arcsec (Mollweide → reprojected locally at use time)
# ---------------------------------------------------------------------------
# 2020 epoch, 30 arcsec (~1 km) global grid; WGS84 version.
if [[ ! -s ghs_pop/GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif ]]; then
  echo "[3/4] GHS-POP 2020..."
  mkdir -p ghs_pop
  curl -fLsS --max-time 600 -o ghs_pop/ghs.zip \
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_4326_30ss/V1-0/GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.zip"
  unzip -o -q ghs_pop/ghs.zip -d ghs_pop/
fi
ls -la ghs_pop/ | head -5

# ---------------------------------------------------------------------------
# 4. NGA World Port Index
# ---------------------------------------------------------------------------
if [[ ! -s wpi/WPI.shp ]]; then
  echo "[4/4] NGA World Port Index..."
  mkdir -p wpi
  # NGA's public distribution URL rotates; try MSI portal first.
  set +e
  curl -fLsS --max-time 120 -A "Mozilla/5.0" \
    -o wpi.zip "https://msi.nga.mil/api/publications/download?type=view&key=16920961/SFH00000/WPI_Shapefile.zip"
  set -e
  if [[ -s wpi.zip ]]; then
    unzip -o -q wpi.zip -d wpi/ || true
  else
    echo "   WPI auto-download failed; user can manually place WPI.shp in $INFRA/wpi/."
  fi
fi

echo
echo "=== Summary ==="
for f in gppd/global_power_plant_database.csv \
         grand/GRanD_dams_v1_3.shp \
         goodd/GOOD2_dams.shp \
         ghs_pop/GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif \
         wpi/WPI.shp; do
  if [[ -s "$INFRA/$f" ]]; then
    sz=$(du -h "$INFRA/$f" | cut -f1)
    echo "  OK  $f  ($sz)"
  else
    echo "  MISSING  $f"
  fi
done

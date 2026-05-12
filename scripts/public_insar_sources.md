# Public InSAR Subsidence Datasets — Scouting Report

Compiled 2026-04-15 for independent validation of the global groundwater storage loss model.

## Summary Table

| # | Source | Coverage | Resolution | Units | Vertical or LOS | Time Window | License | Access | Approx. Size | Registration |
|---|--------|----------|------------|-------|-----------------|-------------|---------|--------|-------------|-------------|
| 1 | EGMS (Copernicus) | Europe (39 EEA member/cooperating countries) | Basic/Calibrated: 20×5 m (full-res, PS/DS points); Ortho: 100×100 m grid | mm/yr | Basic/Calibrated: LOS (asc+desc); **Ortho: vertical + E-W** | 2016–present (annual updates; latest two releases available) | Copernicus open licence | EGMS Explorer (web portal); EU Login required | ~100s of GB (point clouds per country) | Yes — free EU Login |
| 2 | CA-DWR TRE ALTAMIRA | California, USA (~200 groundwater basins) | 100 m grid (IDW interpolation, 500 m search radius) | mm | **Vertical** (18 mm accuracy at 95% CI) | 2015-01 to 2022-04 (quarterly updates) | Not specified (state open data portal) | Direct HTTP download (data.cnra.ca.gov) | ~2–5 GB (CSV + geodatabase + rasters) | No |
| 3 | USGS ScienceBase (regional) | Coachella Valley, Las Vegas, Houston, Central Valley CA, others | Varies (interferograms at native Sentinel-1/TerraSAR-X resolution) | mm (phase converted) | LOS (individual interferograms) | 1992–2023 (varies by site) | USGS public domain | Direct HTTP (sciencebase.gov) | ~100 MB–1 GB per site | No |
| 4 | CONUS Nationwide Subsidence Map (Xiong et al. 2026) | Contiguous US (48 states + DC) | 40 m | mm/yr (implied) | LOS (ascending only) | 2019–2021 | Academic (check publication) | Author website: http://47.119.124.134/insarclub/ | Unknown (single mosaic) | Unclear |
| 5 | ARIA-S1-GUNW (JPL/ASF) | Global (>1M products; focused on hazard areas) | 90 m pixel spacing | Radians (unwrapped phase) | LOS | 2014–present (Sentinel-1 era) | NASA open data policy | ASF Vertex portal (vertex.daac.asf.alaska.edu); NASA Earthdata Login | ~250 MB per NetCDF product; PBs total | Yes — free NASA Earthdata |
| 6 | COMET-LiCSAR | Global tectonic/volcanic belt (expanding) | ~100 m (0.001° WGS-84) | Radians (wrapped/unwrapped phase); mm/yr via LiCSBAS | LOS | 2014–present (within 2 weeks of acquisition) | Copernicus Sentinel licence | COMET-LiCS portal + CEDA Archive (HTTP/FTP) | 10s of TB total | No |
| 7 | COMET Subsidence Portal | Iran (99 subsiding regions) | ~100 m | mm/yr (LOS velocity) | LOS | 2015–present | Copernicus Sentinel licence | comet-subsidencedb.org (interactive portal) | ~1–5 GB for Iran | No |
| 8 | Iran Nationwide InSAR (Haghighi & Motagh 2024) | Iran (country-wide) | 100 m | mm/yr | **Vertical** (LOS projected to vertical) | 2014–2020 | CC BY 4.0 | Zenodo: doi.org/10.5281/zenodo.10815578 | 76.7 MB (3 GeoTIFFs + 1 JPG) | No |
| 9 | GEE Global Land Subsidence (Hasan et al.) | Global | ~2 km | Probability + class (≥1 cm threshold) | Classification only (not continuous rate) | 2013–2019 | CC BY | GEE asset: `projects/sat-io/open-datasets/global_subsidence/` | ~50 MB (raster) | GEE account |
| 10 | Geoscience Australia InSAR | Australia (~350,000 km²; Great Artesian Basin + 2 other regions) | ~20–90 m (Sentinel-1 based, PyRate processed) | mm/yr | LOS (Sentinel-1 geometry) | 2016–2020 | CC BY 4.0 (Australian Govt) | GA product catalogue (ecat.ga.gov.au) | ~5–20 GB estimated | No |
| 11 | Japan GSI InSAR | Japan (urban subsidence areas + volcanic zones) | 20–100 m (depends on multilooking) | mm (interferometric phase converted) | LOS | 2006–present (ALOS + Sentinel-1) | Restricted: requires application form for citation/reuse | GSI SAR website (vldb.gsi.go.jp) | Varies (interferograms per site) | Yes — application form |
| 12 | ESA Geohazards Platform (GEP) | Global (on-demand processing) | User-configurable (Sentinel-1 resolution) | mm/yr (P-SBAS output) | LOS | 2014–present | Copernicus / ESA terms | On-demand cloud processing (geohazards-tep.eu) | Processing platform, not pre-built dataset | Yes — free ESA registration |
| 13 | NISAR (NASA/ISRO) | Global (12-day repeat) | 3–10 m (L-band) | mm (interferometric products) | LOS (L+S band; ascending + descending) | 2025-07 launch; first L-band data Feb 2026; full cal/val ~mid-2026 | NASA/ISRO open data | ASF DAAC + ISRO Bhoonidhi | PBs (global SAR archive) | Yes — NASA Earthdata / Bhoonidhi |
| 14 | Capella Space Mexico City | Mexico City metro | ~0.5 m (X-band spotlight) | mm (via user PSI processing) | LOS | Jun–Aug 2024 (18 scenes, ~3-day repeat) | Capella sample data licence | capellaspace.com (sample dataset) | ~few GB | Registration likely |

---

## Per-Source Notes

### 1. EGMS — European Ground Motion Service

The EGMS is the flagship continental-scale InSAR monitoring product, operated by Copernicus Land Monitoring Service. It processes all Sentinel-1 acquisitions over Europe using a distributed network of InSAR processors (including TRE ALTAMIRA). Three product levels exist: **Basic** (full-resolution LOS PS/DS point velocities on ascending and descending orbits), **Calibrated** (same resolution but anchored to GNSS reference), and **Ortho** (resampled to 100 m grid with decomposed vertical and East-West components). The Ortho product is directly usable for subsidence validation without LOS decomposition. Annual updates are provided; as of early 2026, the 2016–present baseline is available. Data is accessed through the EGMS Explorer portal, which requires a free EU Login. Bulk download is possible but cumbersome — data is organized by tiles and must be queried through the explorer interface. The total data volume across Europe is very large (hundreds of GB for point cloud products).

**Verdict:** Highest priority for European aquifer validation. The Ortho vertical product can be directly compared to our subsidence predictions.

### 2. CA-DWR TRE ALTAMIRA (California)

This is a production-grade subsidence monitoring dataset commissioned by the California Department of Water Resources under the Sustainable Groundwater Management Act (SGMA). TRE ALTAMIRA Inc. processes Sentinel-1A data to produce vertical displacement measurements at 100 m resolution across >200 California groundwater basins. The key advantage is that displacement is already projected to **vertical** with quantified accuracy (18 mm at 95% CI). Data is available in multiple formats (CSV points, ArcGIS geodatabase, interpolated rasters) via direct download from California's Open Data portal. Quarterly updates through at least April 2022 are confirmed. This dataset was already validated in our D3 work.

**Verdict:** Already proven working. Essential for San Joaquin / Central Valley validation.

### 3. USGS ScienceBase Regional Datasets

The USGS publishes InSAR results for specific study areas as individual ScienceBase catalog items. Notable datasets include: Coachella Valley (1995–2017, TerraSAR-X + Sentinel-1A interferograms), Las Vegas Valley (1992–1999, ERS interferograms), Houston-Galveston (various Sentinel-1 studies), and Central Valley California (historical). These are mostly raw or stacked interferograms rather than processed velocity maps, so they require additional InSAR time-series analysis to extract subsidence rates. Coverage is patchy and site-specific. The Las Vegas data is quite old (1990s).

**Verdict:** Useful supplements for US validation but require post-processing. The CONUS nationwide map (#4) is more practical.

### 4. CONUS Nationwide Subsidence Map (Xiong et al. 2026)

A landmark recent study published in Remote Sensing of Environment (Jan 2026) produced the first high-resolution (40 m) nationwide land subsidence map for the contiguous United States. Derived from 23,391 ascending Sentinel-1 images (2019–2021), it identifies ~45,666 km² of subsiding area across all 48 states. The data is reportedly available on the authors' website. The map uses deep learning for subsidence area extraction. This is ascending-only LOS, so decomposition to vertical would require assumptions about horizontal motion. Major subsidence hotspots identified include Central Valley CA, Houston TX, Phoenix AZ, and agricultural regions.

**Verdict:** High priority — if the download link works, this is the single best US-wide validation dataset. Verify data availability and format.

### 5. ARIA-S1-GUNW (JPL / Alaska Satellite Facility)

The ARIA project at JPL produces standardized geocoded unwrapped interferograms (GUNWs) from Sentinel-1 data, distributed via the ASF DAAC. Over 1 million products are archived, covering hazard-prone areas globally. Each product is a CF-compliant NetCDF4 file at 90 m pixel spacing containing unwrapped phase, coherence, connected components, and correction layers. These are individual interferogram pairs — not velocity maps. To derive subsidence rates, users must run time-series analysis (e.g., MintPy, ARIA-tools). The global coverage is not wall-to-wall but focuses on pre-defined frames over tectonic/volcanic/subsidence areas. Requires free NASA Earthdata login.

**Verdict:** Powerful but high-effort: provides raw interferograms, not ready-made velocity maps. Best suited for filling gaps where no processed product exists.

### 6. COMET-LiCSAR

The Centre for Observation and Modelling of Earthquakes, Volcanoes and Tectonics (COMET) at University of Leeds operates LiCSAR, an automated Sentinel-1 InSAR processing system. It produces wrapped/unwrapped interferograms and coherence maps at ~100 m resolution, initially focused on the Alpine-Himalayan tectonic belt but expanding globally. Products are freely downloadable via an interactive portal and the CEDA archive. The companion LiCSBAS package converts interferogram stacks to velocity maps and time series. New interferograms are available within ~2 weeks of Sentinel-1 acquisition.

**Verdict:** Excellent for Central/South Asia and Middle East. Requires LiCSBAS processing to get velocity maps. Good coverage of major subsidence regions (Iran, Pakistan, Central Asia).

### 7. COMET Subsidence Portal

A specialized portal cataloguing subsidence time series for 99 regions in Iran, derived from Sentinel-1 data processed through LiCSAR/LiCSBAS. Provides interactive visualization and data download. Measurements are in LOS direction. This is essentially a curated subset of LiCSAR products focused on Iranian aquifer subsidence.

**Verdict:** Directly relevant for Iran validation. Overlaps with #8 but provides time-series rather than just mean rates.

### 8. Iran Nationwide InSAR (Haghighi & Motagh 2024)

The most download-ready dataset for Iran: three GeoTIFFs on Zenodo (76.7 MB total) containing annual subsidence rate, seasonal amplitude, and subsidence mask for all of Iran at 100 m resolution, derived from >6000 Sentinel-1 scenes (2014–2020). Critically, the rates are **projected from LOS to vertical**, making them directly comparable to our model predictions. Licensed CC BY 4.0.

**Verdict:** Top priority for Iran/Middle East validation. Small download, vertical displacement, clear licence.

### 9. GEE Global Land Subsidence (Hasan et al.)

This is actually the dataset from our own study lineage (Hasan, Smith, Vajedian et al.) hosted on the GEE community catalog. It provides global subsidence probability and class predictions at ~2 km resolution for 2013–2019. This is a classification/probability product, not continuous subsidence rates — it flags areas where subsidence ≥1 cm is likely but does not give mm/yr rates. Useful as a spatial prior but not for quantitative rate validation.

**Verdict:** Not suitable for continuous rate validation. Could be used for binary presence/absence comparison.

### 10. Geoscience Australia InSAR

Geoscience Australia has produced InSAR ground motion products over three regions covering ~350,000 km² of Australia, including the Great Artesian Basin. Processing uses Sentinel-1 data (2016–2020) with their open-source PyRate software. Products include velocity maps and displacement time series. Data is accessible through the GA product catalogue (ecat.ga.gov.au), though specific download links for the processed velocity maps may require browsing the catalogue.

**Verdict:** Useful for Australian aquifer validation (Great Artesian Basin is one of the world's largest). May require contacting GA for bulk download.

### 11. Japan GSI InSAR

Japan's Geospatial Information Authority (GSI) publishes InSAR interferograms for subsidence monitoring areas (mainly urban plains) and volcanic regions. Data spans ALOS (2006–2011) and Sentinel-1 eras. However, access is restrictive: an application form is required for reuse/citation, and data appears to be published as image products (interferograms) rather than downloadable GeoTIFFs. Coverage is limited to specific monitoring zones, not nationwide.

**Verdict:** Low priority due to access restrictions and limited format. Published research (e.g., Morishita et al. 2020 in PEPS) provides better-formatted nationwide Japan InSAR results using LiCSBAS — check if their processed data is publicly available.

### 12. ESA Geohazards Exploitation Platform (GEP)

GEP is a cloud processing platform, not a pre-built dataset. Users can run P-SBAS or other InSAR chains on Sentinel-1 data for any area of interest. It also hosts EGMS Ortho vertical products. The main value is for generating custom velocity maps over regions not covered by existing products. Processing is free but requires ESA registration and is limited by platform quotas.

**Verdict:** Fallback option for filling gaps. Not a download source — a processing facility.

### 13. NISAR (NASA/ISRO)

NISAR launched July 2025 and began releasing L-band SAR data in February 2026. Over 100,000 Level 1–3 products are already available via ASF DAAC. The L-band signal penetrates vegetation better than Sentinel-1 C-band, making it valuable for tropical and vegetated aquifer regions. Full global coverage at 12-day repeat with 3–10 m resolution. However, the mission is very new — no multi-year velocity maps exist yet, and full calibration/validation is ongoing (expected mid-2026). Interferometric products will eventually enable subsidence mapping, but this requires accumulating sufficient temporal baseline.

**Verdict:** Not yet usable for subsidence rates (insufficient temporal baseline). Flag for future work — NISAR will be transformative for tropical aquifer subsidence within 1–2 years.

### 14. Capella Space Mexico City

Capella Space offers a free sample dataset of 18 X-band SAR scenes over Mexico City (Jun–Aug 2024, ~3-day repeat). Users must process their own PSI/InSAR time series. The short temporal baseline (2 months) limits velocity estimation accuracy but Mexico City's extreme subsidence rates (up to 30 cm/yr) are detectable even in short stacks. X-band has limited penetration and high atmospheric sensitivity.

**Verdict:** Niche supplement for Mexico City validation only. Requires PSI processing expertise.

---

## Coverage Map (Text)

### Well-Covered Regions (processed velocity maps available for download)
- **Europe**: EGMS Ortho provides wall-to-wall vertical velocity at 100 m (39 countries)
- **California, USA**: CA-DWR TRE ALTAMIRA provides 100 m vertical displacement
- **Iran**: Haghighi & Motagh (Zenodo) provides 100 m vertical velocity nationwide
- **Contiguous US**: Xiong et al. 2026 provides 40 m LOS velocity (ascending only)

### Partially Covered (interferograms available, need processing)
- **Global tectonic belt** (Alpine-Himalayan): COMET-LiCSAR interferograms
- **Global hazard areas**: ARIA-S1-GUNW interferograms via ASF
- **Australia**: GA InSAR over ~350,000 km² (3 regions)
- **Japan**: GSI interferograms for urban subsidence zones

### Major Gaps
- **Sub-Saharan Africa**: No known public InSAR subsidence datasets
- **Southeast Asia** (Indonesia, Vietnam, Thailand, Bangladesh): Heavy subsidence known but no pre-processed public datasets (Sentinel-1 data exists for custom processing)
- **South America** (Sao Paulo, Buenos Aires, Lima): No pre-processed public datasets
- **China**: Extensive research publications but no centralized public dataset portal; GeoCloud (geocloud.cgs.gov.cn) may have data but access is unclear
- **India**: No pre-processed public InSAR subsidence datasets; NISAR will help in future
- **Central Asia** (Pakistan, Afghanistan, Central Asian republics): LiCSAR interferograms exist but no processed velocity maps
- **Mexico** (beyond Mexico City): Country-scale research published but processed data not publicly shared

### Aggregate Global Coverage Estimate
- **Directly downloadable processed velocity maps**: ~15–20% of global land area (Europe + CONUS + Iran + California)
- **With interferogram processing (LiCSAR + ARIA)**: ~40–50% of global aquifer-relevant areas
- **True gaps** (no Sentinel-1 coverage or processing): <5% of land (high latitudes, small islands)
- **Practical gaps** (data exists but not processed/published): ~50% of global aquifers, concentrated in tropics, Africa, and South/Southeast Asia

---

## Recommended Download Order

For a global validation rollout, prioritize sources that provide **processed vertical displacement rates** with minimal post-processing:

1. **Iran (Zenodo)** — 76.7 MB, vertical, CC BY 4.0, instant download. Covers a major subsidence hotspot.
2. **CA-DWR TRE ALTAMIRA** — Already proven working. Vertical displacement, direct download.
3. **EGMS Ortho** — Vertical + E-W at 100 m for all of Europe. Requires EU Login but no processing. Download by country/tile.
4. **CONUS Nationwide (Xiong et al.)** — 40 m LOS for all US. Check if download link is functional; LOS-to-vertical conversion needed.
5. **Geoscience Australia** — Browse GA catalogue for Great Artesian Basin velocity maps.
6. **COMET Subsidence Portal (Iran)** — Complements #1 with time-series data.
7. **COMET-LiCSAR + LiCSBAS** — Process velocity maps for Central/South Asia (Pakistan, Afghanistan, India).
8. **ARIA-S1-GUNW + MintPy** — Fill remaining gaps (Indonesia, Mexico, South America) by processing Sentinel-1 interferograms.
9. **NISAR** — Monitor for first global velocity products (expected late 2026 / early 2027).

### Priority Score by Validation Impact

| Priority | Source | Aquifer Regions Covered | Effort |
|----------|--------|------------------------|--------|
| P0 | Iran (Zenodo) | Tehran, Isfahan, Mashhad basins | Trivial |
| P0 | CA-DWR | San Joaquin, Sacramento, Salinas valleys | Trivial |
| P1 | EGMS Ortho | Po Valley, Guadalquivir, Dutch polders, North German Plain | Low |
| P1 | CONUS Map | High Plains, Mississippi Alluvial, Phoenix AMA, Houston | Low-Medium |
| P2 | GA InSAR | Great Artesian Basin | Medium |
| P2 | LiCSAR+LiCSBAS | Indus, Helmand, Amu Darya basins | High |
| P3 | ARIA+MintPy | Jakarta, North China Plain, Mekong Delta | High |
| Future | NISAR | Global tropical aquifers | TBD |

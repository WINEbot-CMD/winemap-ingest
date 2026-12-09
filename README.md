# winemap-ingest

The hourly data job behind **Winemap Live / Season**: precipitation sums for the Netherlands from KNMI radar data.
The viewer itself lives in a separate (private) repository; this repository only holds the job that prepares the data.

## What it makes

Cloud-optimised GeoTIFFs on the RD New 1 km grid (EPSG:28992, 300 × 340 cells, float32 mm, NaN = no data), stored
in a Cloudflare R2 bucket:

| Key | Content |
|---|---|
| `rain/hour/YYYY/YYYY-MM-DD.tif` | 24 bands, band *i* = the hour starting at *i*:00 UTC |
| `rain/day/YYYY/YYYY-MM-DD.tif` | the precipitation day from 08:00 UTC on that date to 08:00 UTC the next day (as KNMI) |
| `rain/cum/YYYY/YYYY-MM-DD.tif` | running total from `cum_start` to the end of that day |
| `rain/mask.tif` | 1 = cells with data (the Netherlands, as in KNMI's final data) |
| `rain/index.json` | the available hours and days, and up to when the data is final |
| `rain/nowcast/YYYYMMDDHHMM.tif` | KNMI nowcast run: 25 bands, 5-minute steps now -> +2 h, in mm/h (kept a day) |
| `rain/nowcast/index.json` | the newest nowcast run and its step times |
| `harmonie/<run>/temp.tif`, `rain.tif` | KNMI HARMONIE 2 km (uwcw-ha-det-nl-s1): 60 bands, 2 m temperature (°C) and rain per hour (mm), the Netherlands, EPSG:4326, 128 x 128 tiles (last 3 runs) |
| `harmonie/index.json` | the newest run, its time steps, files and grid (`harmonie.yml`, hourly) |

A sum over any period (this season, or chosen days) is `cum[last day] − cum[day before the first]`: two files.

## Sources (KNMI, CC BY 4.0)

- **Final** (gauge-adjusted, climatological): `rad_nl25_rac_mfbs_01h`, one zip per year, for the backfill.
- **Real-time**: `nl_rdr_data_rtcor_5m`, 5-minute sums, added up per hour by the hourly job.
- **Nowcast**: `radar_forecast` 2.0, a new run every 5 minutes (workflow `nowcast.yml`).

Once a day (`final.yml`) the job checks whether KNMI updated the yearly archive and replaces the real-time hours
with final ones, then makes the day sums and running totals again from there.

`final_until` in the index tells which hours are final; later hours are real-time (replaced by final data later).
Real-time data is cut to the same area as the final data, so sums over both stay comparable.

## Running

```sh
pip install -r requirements.txt -r requirements-dev.txt
pytest -q

export KNMI_API_KEY=...            # free key from the KNMI Data Platform
export WX_STORE=r2                 # or a local folder
export R2_ACCOUNT_ID=... R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... R2_BUCKET=winemap-wx

# once: final hourly sums from KNMI's yearly zips (downloaded into --zips)
python -m winemap_ingest.rain backfill --zips data/zips --start 2019-10-01T08 --until 2026-09-30T08
# every hour (GitHub Actions, .github/workflows/rain.yml): the newest real-time hours
python -m winemap_ingest.rain live --max-hours 48
```

The job keeps to KNMI's request limit (1 000 per hour per key) and leaves a reserve for other jobs; when the limit is
close it stops and the next run continues where it stopped.

On Windows with PostGIS installed, unset `PROJ_LIB` / `GDAL_DATA` first: the wheels bring their own PROJ data.

Data: © KNMI, CC BY 4.0.

## Climate data (Winemap docs/24)

`winemap_ingest/climate.py` + `.github/workflows/climate.yml`: KNMI daily 1 km grids (tg, tn, tx, rr) and ERA5-Land
Europe (0.1°) -> one int16 NetCDF per variable per month in the private R2 bucket `winemap-climate`
(`climate/{knmi/nl,era5land/eu}/<var>/<year>/<year>-<mm>.nc`). Newest first; every run continues where the last
stopped. Secrets: `KNMI_DOWNLOAD_KEY` (the download key, not the rain jobs' key), `CDS_API_KEY`,
`R2_CLIMATE_ACCESS_KEY_ID`, `R2_CLIMATE_SECRET_ACCESS_KEY` (+ `R2_ACCOUNT_ID`). The laptop's own downloads go in with
`python -m winemap_ingest.climate pack-knmi|pack-era5 <raw dir> <years>`.

## Live PowerSync keep-alive: a new start token

Live sign-ins need a real CAPTCHA, so the daily keep-alive renews a saved session instead (`health.renewed_token`).
When the status page / ntfy says **"live session ended ... a new KEEPALIVE_LIVE_REFRESH_TOKEN is needed"**, give it a
new start token, once:

1. Open a **private (incognito) window** at https://app.vinecontext.com and sign in as the keep-alive account
   (`KEEPALIVE_LIVE_EMAIL` / `KEEPALIVE_LIVE_PASSWORD`).
2. F12 → Console, paste (copies the token to the clipboard without showing it):
   `copy(JSON.parse(localStorage.getItem(Object.keys(localStorage).find(k => k.endsWith('-auth-token')))).refresh_token)`
3. **Close the window without signing out.** Signing out ends the session; an open window keeps renewing it itself,
   and a token renewed in two places ends the session too (that is what broke it in Nov 2026).
4. `gh secret set KEEPALIVE_LIVE_REFRESH_TOKEN -R WINEbot-CMD/winemap-ingest` and paste the token.

The next daily try sees a new seed and continues from it. Never use the keep-alive account in an ordinary browser.

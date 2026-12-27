# Heights, weather and imagery

How the three enter a scenario, and what is assumed on the way. Reviewed on 2026-12-26. The commands are in [USAGE.md](USAGE.md#build-scenarios), the sources in [DATA_AND_VALIDATION.md](DATA_AND_VALIDATION.md#sources), and the checks of the first families in [history](history/FIRST_REAL_FAMILIES.md).

## Heights

`terrain_acquire` reads the scenarios and saves one height per 100 m cell.

- **Spain:** the IGN model on its native 25 m grid, read between points at every cell centre, also in UTM zones 29 and 31 (D-113). The native file is kept with its hash.
- **Elsewhere:** Copernicus GLO-30, nearest point. It includes trees and buildings, so the slope in woodland is less certain.
- **Families built before 2026-12-22** hold displaced heights. The [effect was measured](EVALUATION.md#displaced-elevations-d-113-2026-12-22) and is small.
- Nothing is published until every area is valid, and no missing height is filled in.

`environment_family` checks that heights, grid and projection match within 0.1 m, turns the rows so that the first is the southern one, and writes `fire.elevation_m`. From there they set the slope in the fire model and reach the controller, which sees them.

## Weather

**Invented (every scenario behind the README except those of EMSR578).** `multi_ignition_family` draws a wind that changes every 900 s and is the same over the whole grid (D-60), with one of four published moisture scenarios (D-74).

**Measured (EMSR578 only).** The station of Baldomar, from Meteocat, in half-hour intervals:

- Speed and direction at 2 m are used as the wind at flame height, with a factor of 1.0 (`--station-wind-factor`). It is an assumption that nobody calibrated.
- Temperature and humidity give the moisture of the dead fuel with Simard's equation, and each size of fuel follows it with its own delay (`--moisture-mode emc_lag`). Sun, shade and rain are left out, and an interval with rain is refused. `fixed` keeps the moisture of the scenario.
- This does not reconstruct the real fire.

**Who knows what.** The simulator holds the whole series. In the `realtime` mode of every published result, a controller reads the interval of this moment and nothing of the next, not even when it begins (D-49, D-136). In `scheduled` mode it only gets finished intervals.

**In the fire model,** each interval has its own speeds, and a front that crosses a change of weather uses each speed for its part of the way.

## Pre-fire Sentinel-2 base imagery (D-50)

`imagery_acquire` gives each area one colour picture from before the fire. The network receives it with the fire drawn over it (D-52), and the viewer uses it as background. It looks for Sentinel-2 L2A scenes from 89 to 14 days before the Copernicus activation. The 14 days are a margin, because the hour of ignition is not known.

Every candidate is screened with its own L2A scene classification (SCL) inside the crop; tile-wide `eo:cloud_cover` is only metadata. Obscured classes are no data, saturated/defective, cloud shadow, cloud medium/high probability, thin cirrus and snow/ice, buffered by 100 m because SCL misses diffuse cloud and shadow edges. The classification is read 100 m beyond the crop, so a cloud just outside it also hides the edge (D-120; the stored images predate this, and only EMSR578 would change, in 0.3 % of its pixels). Unclassified pixels are kept because they persist on bright bare ground in every scene. Scenes are ranked by obscured crop fraction and then recency. The image is a best-available-pixel composite: each pixel comes from the highest-ranked scene in which it is clear, using up to ten scenes; acquisition fails rather than leaving an obscured pixel. Each filler scene is matched to the primary scene by per-channel mean and standard deviation over pixels clear in both, which reduces visible seams but does not remove phenological differences between dates. The manifest lists every screened scene and the pixel fraction each contributing scene supplies, so a multi-date composite is never presented as one acquisition.

**Downloads.** Eight scenes are screened at once, the files are opened without asking for a directory listing, and a failed request is repeated up to four times, waiting 1, 2, 4 and 8 s when `imagery_acquire` itself repeats it. A missing file or a refused request is not repeated. The result does not change. Against a local server with 47 scenes and 0.1 s of delay per request, one area took 2.2 s instead of 62 s; with no delay, 0.39 s instead of 0.47 s.

The `visual` (TCI) asset, 8-bit true colour at 10 m native sampling, is reprojected with Rasterio bilinear resampling to the scenario CRS at 8 pixels per 100 m cell (12.5 m/pixel); SCL uses nearest-neighbour. This is close to the native resolution. The networks read a version reduced to 4 pixels per cell. Arrays are saved as `<activation>.npy` (uint8, `[rows·8, cols·8, 3]`, row 0 at the southern edge like the simulator grid) with a north-up PNG preview. `load_activation_image` returns the array only if grid, CRS, shape, dtype and SHA-256 match the manifest. Downsampling verifies every input array's shape, dtype and SHA-256 before writing any derivative and records the measured source digest. Images and manifests stay out of Git; the attribution "Contains modified Copernicus Sentinel data" with its year applies to any redistributed derivative.

**Limits:** it is a display product and not calibrated values; the vegetation may have changed before the fire; a composite can show a seam between dates.

# Snow Radar Gallery

Turns a folder of CReSIS Snow Radar files into a website: the flight lines on a satellite map, and a raw and a cleaned image of every frame. Consecutive frames can be joined along the flight.

Demo: https://gilikurts.github.io/snow-radar-gallery/

## Run

```
pip install -r requirements.txt
python build_gallery.py --data my_frames/ --out my_site/
```

Open `my_site/index.html`, or upload the folder to any web host. No server is needed. The map needs an internet connection.

Input: Snow Radar echograms from [CReSIS](https://data.cresis.ku.edu/data/snow/), named `Data_YYYYMMDD_SS_FFF.mat`. Other radars are not supported.

Options: `--title`, `--workers` (flight lines processed in parallel), `--skip` (turn processing steps off), and the layers below.

## Elevation model (optional)

`--dem dem.tif` takes the surface heights from a GeoTIFF, such as [ArcticDEM](https://www.pgc.umn.edu/data/arcticdem/), instead of from the radar, so the height profile has no gaps where the radar lost the surface. `--dem-name` sets the source shown above the profile.

## Glacier outlines (optional)

`--outlines FILE ...` draws glacier outlines on the map, from shapefiles such as the [Randolph Glacier Inventory](https://www.glims.org/RGI/) or GeoJSON. `--outlines-name` sets the source shown in the legend.

## Surface mass balance (optional)

`--smb grid.csv` draws SMB on the map and along each frame. `--smb-name` sets the source shown in the legend. The file is a grid with the columns `lat,lon,smb` (mm w.e. per year).

`demo_smb.csv` is an example: the RACMO2.3 1996-2015 mean at 1 km (Noël et al., 2018, [doi:10.1594/PANGAEA.881315](https://doi.org/10.1594/PANGAEA.881315), CC BY 3.0), converted to CSV and cut to the cells around the frames of the demo:
20150507_03_148 to 176 (Barnes), 20150507_05_120 to 138 (Devon), 20190415_03_075 to 092 (Agassiz), 20150420_02_003 to 019 (Penny). They passed a filter that keeps frames on glaciers (RGI 6.0) with a usable signal. The demo also has 20180523_04_010 to 013 (St. Elias Mountains), not filtered and without SMB.

## Data sources

Radar: CReSIS, University of Kansas. Heights in the demo: ArcticDEM v4.1 mosaic, 100 m (Polar Geospatial Center). Glacier outlines in the demo: RGI 6.0. Map: [Sentinel-2 cloudless](https://s2maps.eu) by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0.

## License

MIT for the code. The data keep the licenses of their sources.

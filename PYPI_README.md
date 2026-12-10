<img src="https://raw.githubusercontent.com/PratyushTripathy/AutoFloods/main/autofloods_logo.png" alt="AutoFloods" width="400">

AutoFloods is a Python package for automated flood mapping at scale from Sentinel-1 SAR imagery, with pluggable data sources (NASA OPERA RTC-S1 by default, Microsoft Planetary Computer as an opt-in) and detection methods (Z-score, Otsu). It maps one tile at a time and scales to many tiles and years through a campaign driver with built-in retries, on a local process pool or Slurm.

AutoFloods is built for large-scale processing: the same code runs a single tile in a notebook or scales to many tiles and years, on your own machine or as Slurm jobs, which it supports natively.

## Quickstart

<!-- TODO: drop --pre once a stable (non-alpha/beta) 0.1.0 release exists -->
Pre-release: `pip install --pre autofloods`

The default source needs a free NASA Earthdata Login, stored once per machine with `autofloods-setup`. See [Earthdata access](https://autofloods.readthedocs.io/en/latest/earthdata-setup.html).

See the documentation for full usage, API reference, and citation details: https://autofloods.readthedocs.io/en/latest/

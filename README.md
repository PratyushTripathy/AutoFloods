![AutoFloods](autofloods_logo.png)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22258068.svg)](https://doi.org/10.5281/zenodo.22258068)
[![Documentation Status](https://readthedocs.org/projects/autofloods/badge/?version=latest)](https://autofloods.readthedocs.io/en/latest/?badge=latest)
[![PyPI](https://img.shields.io/pypi/v/autofloods.svg)](https://pypi.org/project/autofloods/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

AutoFloods is a Python package for automated flood mapping at scale from Sentinel-1 SAR imagery. It maps flooded areas over large regions by splitting them into tiles and processing each one independently, so the same workflow scales from a single tile to a country-sized run.

AutoFloods is built for large-scale processing: the same code runs a single tile in a notebook or scales to many tiles and years, on your own machine or as Slurm jobs, which it supports natively.

Both the data source and the flood-detection method are pluggable. `MPCSource` (Microsoft Planetary Computer) and `OPERASource` (NASA OPERA RTC-S1) are interchangeable STAC data backends. `ZScoreDetector` (default) flags anomalies against a dry-season baseline. `OtsuDetector` classifies each scene against its own histogram and needs no baseline. New sources or detectors can be added without changing the rest of the pipeline.

`OPERASource` is the default and needs a free NASA Earthdata Login, stored once per machine with `autofloods-setup`. You can run AutoFloods from Python with `flood_mapper`, from a YAML config with `scripts/run_autofloods.py`, or with the campaign driver `autofloods-campaign` for many tiles and years. The campaign driver keeps its state on disk, reruns failed tile-years and retries transient network errors. It runs on a local process pool by default or on Slurm. Each tile-year yields per-date flood class rasters and monthly flood counts; the campaign driver also writes a flood-duration raster unless postprocess.duration is false.

Full documentation, including setup and usage, is available at [autofloods.readthedocs.io](https://autofloods.readthedocs.io/en/latest/).

**Suggested citation**<br/>
The algorithm of this flood mapping workflow is an extension of our previous work on open-source flood mapping tools. If you are using this repository (or part of it) for your own work, consider citing the following:

Tripathy, P., & Malladi, T. (2022). Global Flood Mapper: a novel Google Earth Engine application for rapid flood mapping using Sentinel-1 SAR. _Natural Hazards_, 114(2), 1341-1363. https://doi.org/10.1007/s11069-022-05428-2<br/>

Agrawal, A., & Tripathy, P. (2026). Global Flood Mapper v2: open-access flood mapping and exposure assessment with Sentinel-1 SAR. _Natural Hazards_, 122(24), 741. https://doi.org/10.1007/s11069-026-08511-0<br/>

Tripathy, P., Malladi, T., Balakrishnan, K., & Parath, N. (n.d.). _AutoFloods: A Python package for automated flood mapping at scale using Sentinel-1 SAR_ [Manuscript in preparation].

**Affiliation**<br/>
Department of Geography, University of California, Santa Barbara.

**Funding**<br/>
This work was supported by National Aeronautics and Space Administration (NASA) under Grant No. 80NSSC25K0392 issued through their Future Investigators in NASA Earth and Space Science and Technology (FINESST) program.

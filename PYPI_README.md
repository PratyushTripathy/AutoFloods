<img src="https://raw.githubusercontent.com/PratyushTripathy/AutoFloods/main/autofloods_logo.png" alt="AutoFloods" width="400">

AutoFloods is a Python package that maps flooded areas from Sentinel-1 SAR imagery for any region and time period. It returns a flood map for every observation date, monthly flood counts, and the number of days each pixel was flooded.

The same code runs a single tile in a notebook or many tiles and years on a local machine or as Slurm jobs. The package comes with NASA OPERA RTC-S1 as its default data source and Z-score and Otsu as its flood detection methods. Both parts are modular, so users can add their own data source or flood mapping algorithm.

See the [documentation](https://autofloods.readthedocs.io/en/latest/) for installation, examples and the API reference.

For AI agents, we have put together a comprehensive entry point, [AGENTS.md](https://github.com/PratyushTripathy/AutoFloods/blob/main/AGENTS.md), that gives full context of the package.

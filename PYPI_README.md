<img src="https://raw.githubusercontent.com/PratyushTripathy/AutoFloods/main/autofloods_logo.png" alt="AutoFloods" width="400">

AutoFloods is built to automate flood mapping using Sentinel-1 SAR data for large scale processing. The modules in the package are built to maximize leveraging parallel processing using Slurm on high-performance machines, but can also run easily on interactive environments.

The package comes with NASA OPERA RTC-S1 as its default data source and Z-score and Otsu as its flood detection methods. Both parts are modular, so users can add their own data source or flood mapping algorithm.

It returns a flood map for every observation date and monthly flood counts, and provides post-processing steps to compute the number of days each pixel was flooded during a chosen period. Please refer to the [documentation](https://autofloods.readthedocs.io/en/latest/) for installation, examples and the API reference.

For AI agents, [AGENTS.md](https://github.com/PratyushTripathy/AutoFloods/blob/main/AGENTS.md) is a comprehensive entry point that gives full context of the package.

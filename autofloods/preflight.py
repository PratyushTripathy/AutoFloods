# autofloods/preflight.py

"""
Early, clear checks that an OPERASource run can start: a NASA Earthdata
Login entry in ~/.netrc and the GDAL command-line tool gdalbuildvrt on
PATH. Nothing here makes a network request or prints a credential.

    from autofloods.preflight import check_opera_setup
    check_opera_setup()            # raises SetupError with setup steps if something is missing
    check_opera_setup(raise_on_fail=False)   # -> dict, for reporting

OPERASource.authenticate() calls this before its first search, and the
campaign driver calls it once before submitting any work.
"""
import netrc
import os
import shutil

EARTHDATA_MACHINE = "urs.earthdata.nasa.gov"
EARTHDATA_SIGNUP_URL = "https://urs.earthdata.nasa.gov/users/new"

SETUP_STEPS = f"""AutoFloods reads NASA OPERA RTC-S1 data (the default source), which needs a free NASA Earthdata Login:
  1. Create an account at {EARTHDATA_SIGNUP_URL} (no approval wait).
  2. Store it for this machine, once, with the interactive helper:
         autofloods-setup
     or from Python:
         from autofloods.authenticate import first_time_setup; first_time_setup()
     This writes a 'machine {EARTHDATA_MACHINE}' entry to ~/.netrc (owner-only permissions).
  3. Re-run. See the 'Earthdata access' page of the documentation for details,
     or use MPCSource (no login; cached reads only) by passing source=MPCSource()."""

VRT_STEPS = """gdalbuildvrt (GDAL command-line tools) is required by OPERASource and is not on PATH.
  conda/mamba (any platform):  conda install -c conda-forge gdal
  Debian/Ubuntu:               sudo apt-get install -y gdal-bin
  A conda environment that installed rasterio from conda-forge already has it (libgdal-core)."""


class SetupError(RuntimeError):
    """Raised by check_opera_setup() when the machine is not set up for OPERASource."""


def earthdata_entry_present(netrc_path=None):
    """True if `netrc_path` (default ~/.netrc) has a login for urs.earthdata.nasa.gov.
    Only the presence of the entry is checked; the credential is never returned."""
    path = os.path.expanduser(netrc_path or "~/.netrc")
    if not os.path.exists(path):
        return False
    try:
        auth = netrc.netrc(path).authenticators(EARTHDATA_MACHINE)
    except (netrc.NetrcParseError, OSError):
        return False
    return bool(auth and auth[0])


def check_opera_setup(netrc_path=None, require_vrt=True, raise_on_fail=True):
    """
    Check the two prerequisites of OPERASource and report or raise.

    Returns a dict: netrc_path, netrc_exists, earthdata_entry,
    gdalbuildvrt (path or None), ok, problems (list of messages).
    With raise_on_fail=True (default) raises SetupError whose message
    lists every missing piece with the steps to fix it.
    """
    path = os.path.expanduser(netrc_path or "~/.netrc")
    vrt = shutil.which("gdalbuildvrt")
    result = {
        "netrc_path": path,
        "netrc_exists": os.path.exists(path),
        "earthdata_entry": earthdata_entry_present(path),
        "gdalbuildvrt": vrt,
        "problems": [],
    }
    if not result["earthdata_entry"]:
        why = f"no {path} file" if not result["netrc_exists"] else f"{path} has no '{EARTHDATA_MACHINE}' entry"
        result["problems"].append(f"Earthdata Login missing ({why}).\n{SETUP_STEPS}")
    if require_vrt and vrt is None:
        result["problems"].append(VRT_STEPS)
    result["ok"] = not result["problems"]
    if raise_on_fail and not result["ok"]:
        raise SetupError("OPERASource setup check failed:\n\n" + "\n\n".join(result["problems"]))
    return result


def describe(result):
    """One line per check, for the setup helper and CLI output."""
    lines = [
        f"Earthdata Login entry in {result['netrc_path']}: {'found' if result['earthdata_entry'] else 'MISSING'}",
        f"gdalbuildvrt: {result['gdalbuildvrt'] or 'MISSING'}",
    ]
    return "\n".join(lines)

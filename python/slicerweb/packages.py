"""Python package installation in the browser.

Desktop Slicer modules install Python packages with slicer.util.pip_install (``pip install``). In the
browser, packages come from the Pyodide distribution or PyPI (micropip), which can only be installed
asynchronously by the web page. pip_install therefore raises ModuleNotFoundError for the first missing
package: the page (SlicerBridge) installs the package and runs the operation again.
"""

import importlib.util
import re


def _requirement_names(requirements):
    if isinstance(requirements, str):
        requirements = requirements.split()
    names = []
    for r in requirements:
        r = r.strip()
        if not r or r.startswith("-"):
            continue
        names.append(re.split(r"[<>=!~\[;@ ]", r, maxsplit=1)[0])
    return names


def pip_install(requirements, *args, **kwargs):
    """slicer.util.pip_install / slicer.packaging.pip_install replacement."""
    names = _requirement_names(requirements)
    for name in names:
        module = name.replace("-", "_").lower()
        if importlib.util.find_spec(module) is None:
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
    completed = kwargs.get("completedCallback")
    if completed:
        completed(0)
    return None


def installed(name):
    """Whether a package of the Pyodide distribution is installed, all of it.

    Not the same as whether Python finds it. The page installs such a package in two steps: its
    files are unpacked, and then its libraries are loaded, one after another while the page goes
    on. Python that runs in between finds the package (importlib.util.find_spec says it is there)
    and cannot import it - and must not try: h5py's first extension module needs the HDF5 library,
    which is not loaded yet, so loading it fails (``Dynamic linking error: undefined symbol
    'H5P_CLS_DATASET_XFER_ID_g'``), and the half-loaded module stays registered as loaded. The
    page then skips it when its turn comes, and every later import of the package fails
    (``dynamic module does not define module export function (PyInit__errors)``) until the page
    is opened again.

    The page lists a package as loaded when the second step is done, which is what is asked here.
    Code that is about to import a package the page may still be fetching - one asked for with
    ensure_in_background - asks this first, and raises ModuleNotFoundError where the answer is no.
    """
    module = name.replace("-", "_").lower()
    if importlib.util.find_spec(module) is None:
        return False
    try:
        import pyodide_js
    except ImportError:
        return True   # not in a browser: nothing installs a package step by step
    try:
        return name in pyodide_js.loadedPackages.object_keys()
    except Exception:
        return True


#: Packages the page has already been asked for, so that it is asked once.
_requested = set()


def ensure_in_background(name):
    """Ask the page to install a package that will be wanted shortly.

    Installing is the page's to do and takes as long as a download; this does not wait for it. It
    is for a package that is not needed yet but is about to be - h5py when a transform turns up in
    the scene, which may be saved as .h5 - so that the call that needs it finds it there. A call
    that finds it missing anyway raises ModuleNotFoundError, which the page answers by installing
    the package and running the call again.
    """
    module = name.replace("-", "_").lower()
    if name in _requested or importlib.util.find_spec(module) is not None:
        return False
    _requested.add(name)
    try:
        import slicerweb_host

        slicerweb_host.installPackage(name)
    except Exception:
        return False
    return True


def install():
    import slicer
    import slicer.util

    slicer.util.pip_install = pip_install
    try:
        import slicer.packaging

        slicer.packaging.pip_install = pip_install
    except ImportError:
        pass

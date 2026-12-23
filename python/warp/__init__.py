"""NVIDIA Warp's API for Slicer Python code running in the browser (see slicerweb.warpcompat)."""

import sys

import slicerweb.warpcompat

# The module itself and not a copy of its names: what Warp code reads from it changes as it is
# used (whether there is a GPU is found out at the first question)
sys.modules[__name__] = slicerweb.warpcompat

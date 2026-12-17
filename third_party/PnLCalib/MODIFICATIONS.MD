# Modifications to PnLCalib

This directory is a copy of [PnLCalib](https://github.com/mguti97/PnLCalib) at upstream commit
`8c87391` (2026-03-17), licensed under the GNU General Public License v2.0 (see `LICENSE`).

The following file was changed for the xg-prediction project in 2026:

- `inference.py`: restructured into separate image and video processing functions, and
  added helpers that build pitch homographies from the projection matrix and save the
  calibration matrices for use by the xg-prediction API.

All other files are unchanged from upstream.

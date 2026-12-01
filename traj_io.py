"""
traj_io.py
==========
Reader for LAGRANTO (WRF version) trajectory output files ("traj.txy.*"),
shared by the trajectory figures.

Each trajectory is returned as a dict mapping column name -> 1-D numpy array
along the trajectory (e.g. 'time', 'XLONG', 'XLAT', 'z', 'W', 'QVAPOR', ...).
Missing values (-999) are converted to NaN. Note that LAGRANTO 'time' is in
hh.mm format (e.g. -1.30 = -1 h 30 min), not decimal hours.
"""

import os
import numpy as np

FILL = -999.0


def read_traj_file(path):
    """Read a LAGRANTO trajectory file. Returns (col_names, trajectories)."""
    with open(path) as f:
        lines = f.readlines()

    # The column header is the last non-blank line before the '---' separator
    col_names  = None
    data_start = 0
    for i, line in enumerate(lines):
        if line.startswith("---"):
            for j in range(i - 1, -1, -1):
                stripped = lines[j].strip()
                if stripped:
                    col_names = stripped.split()
                    break
            data_start = i + 1
            break

    if col_names is None:
        raise ValueError(f"Could not parse column header from {path}")

    # Trajectories are blocks of rows separated by blank lines
    trajectories = []
    current      = []
    for line in lines[data_start:]:
        stripped = line.strip()
        if stripped == "":
            if current:
                trajectories.append(_parse_block(current, col_names))
                current = []
        else:
            current.append(stripped)
    if current:
        trajectories.append(_parse_block(current, col_names))

    return col_names, trajectories


def _parse_block(lines, col_names):
    n_cols = len(col_names)

    def parse_row(line):
        # Values that overflow their field are written with '*'; rows that are
        # cut short are padded with the fill value
        vals = [float(tok.rstrip("*")) for tok in line.split()][:n_cols]
        if len(vals) < n_cols:
            vals += [FILL] * (n_cols - len(vals))
        return vals

    data = np.array([parse_row(l) for l in lines])
    traj = {}
    for k, name in enumerate(col_names):
        col = data[:, k].copy()
        col[col <= FILL + 1] = np.nan
        traj[name] = col
    return traj


def load_trajectories(traj_file, heights=None):
    """Load every trajectory in traj_file, optionally keeping only those
    released at the given heights (m MSL). Returns (col_names, trajs), or
    (None, []) if the file is missing or no trajectories match."""
    if not os.path.exists(traj_file):
        print(f"  Trajectory file not found: {traj_file}")
        return None, []

    col_names, trajs = read_traj_file(traj_file)
    print(f"  {len(trajs)} trajectories loaded from {os.path.basename(traj_file)}")

    if heights is not None:
        trajs = [t for t in trajs
                 if np.isfinite(t["z"][0]) and int(round(t["z"][0])) in heights]
        print(f"  {len(trajs)} trajectories at {sorted(heights)} m MSL")

    return col_names, trajs

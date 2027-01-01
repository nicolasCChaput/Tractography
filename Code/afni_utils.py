"""
afni_utils.py

Small helpers to call AFNI programs from Python.

AFNI only runs on Linux/macOS. I installed it on my Windows machines inside WSL, so
every command is forwarded to `wsl bash -ic "<command>"` (interactive shell, because the
AFNI folder ~/abin is added to the PATH in ~/.bashrc).

On Linux/macOS, the command is run directly. Windows paths (C:/...) are translated to their WSL equivalent (/mnt/c/...).

Authors: Nicolas Claveau-Chaput
"""

import os
import shlex
import shutil
import subprocess
from pathlib import Path


def use_wsl():
    """
    True when AFNI must be reached through WSL (Windows without a native AFNI).
    """

    return os.name == "nt" and shutil.which("3dinfo") is None


def afni_path(path):
    """
    Convert a local path into a path that the AFNI shell can read.

    Parameters
    ----------
    path : str or Path
        Local path (file or folder). It does not need to exist yet.

    Returns
    -------
    str
        "/mnt/c/..." when running through WSL, the absolute path otherwise.
    """

    path = Path(path).resolve()
    if not use_wsl():
        return str(path)

    drive = path.drive.rstrip(":").lower()          # "C:" -> "c"
    return f"/mnt/{drive}" + path.as_posix()[len(path.drive):]


def run_afni(args, log_file=None):
    """
    Run one AFNI command and return what it printed on stdout.

    Parameters
    ----------
    args : list of str
        Program name followed by its arguments. Paths must already be converted with afni_path().
        AFNI sub-brick selectors (ex: "stats.nii.gz[Task#0_Tstat]") are safely quoted here.
    log_file : str or Path, optional
        Text file where the command and its messages are appended. Useful to keep every
        command used for the report.

    Returns
    -------
    str
        Standard output of the program.
    """

    command = " ".join(shlex.quote(str(a)) for a in args)
    full_command = ["wsl", "bash", "-ic", command] if use_wsl() else ["bash", "-c", command]

    result = subprocess.run(full_command, capture_output=True, text=True)

    # The interactive shell of WSL prints harmless job-control warnings, we drop them.
    stderr = "\n".join(line for line in result.stderr.splitlines()
                       if "terminal process group" not in line and "job control" not in line)

    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"$ {command}\n")
            if stderr.strip():
                f.write(stderr.strip() + "\n")
            f.write("\n")

    if result.returncode != 0:
        raise RuntimeError(f"AFNI command failed:\n{command}\n{stderr}")

    return result.stdout

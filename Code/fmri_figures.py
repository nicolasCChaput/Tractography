"""
fmri_figures.py

Question 1 c) - Figures summarizing the activation areas.

Overview:
Starting from the activation areas of question 1b, we make one 2D figure (matplotlib) and
prepare the files for one 3D figure (MI-Brain).
We stay in the fMRI space here: the headers of the fMRI and of the T1 do NOT share the same origin
(the areas land outside the skull if the T1 is used without registration).
The real registration fMRI -> T1 is done in Question 3.

Figures:
    1. 2D figure (fmri_activation_2d.png)
        Top    : maximum intensity projections (MIP) of the activation areas in the 3 orientations,
                 drawn over the mean projection of the mean EPI ("glass brain"). For every projection
                 ray we show the area containing the highest t value, so that a deep area is not
                 hidden behind a superficial one.
        Bottom : axial slices of the thresholded t map, and the mean time course of every area
                 compared with the ideal course of the task.
    2. 3D figure (MI-Brain)
        MI-Brain is a GUI, so the screenshot is taken by hand: load fmri_mean.nii.gz as the
        background and activation_labels.nii.gz (or regions/region_XX.nii.gz) on top.

Arguments
    --fmri_dir (REQUIRED) : string
        Folder containing the outputs of fmri_preprocessing and fmri_activation.
    --ideal (REQUIRED) : string
        Ideal time course of the task, drawn with the time course of every area.
    --names : string
        Text file with the name of every area (one per line, in the order of the labels).
        Generic names ("Area 1", ...) are used when it is not given.

Usage example (from the Code folder)
    python main.py fmri_figures `
    --fmri_dir ../Results/fmri `
    --ideal ../Data/ideal.txt `
    --names ../Results/fmri/region_names.txt

Authors: Nicolas Claveau-Chaput
"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# Projection axis and displayed axes for an image in RAS orientation (x: L->R, y: P->A, z: I->S)
VIEWS = {
    "Sagittal (seen from the right)": {"axis": 0, "x_axis": 1, "y_axis": 2},
    "Coronal (seen from the back)": {"axis": 1, "x_axis": 0, "y_axis": 2},
    "Axial (seen from above)": {"axis": 2, "x_axis": 0, "y_axis": 1},
}


def load_ras(path, dtype=np.float32):
    """
    Load a NIfTI and reorient it to RAS, so that the array axes have a known meaning.
    Returns the data and the voxel size.
    """
    img = nib.as_closest_canonical(nib.load(path))

    return img.get_fdata(dtype=np.float32).astype(dtype), img.header.get_zooms()[:3]

def read_region_names(path, n_regions):
    """
    Names of the areas, read from a text file (one name per line, in the order of the
    labels). Generic names are used when no file is given.
    """
    names = [f"Area {i}" for i in range(1, n_regions + 1)]
    if path is not None:
        with open(path, encoding="utf-8") as f:
            given = [line.strip() for line in f if line.strip()]
        names[:len(given)] = given[:n_regions]

    return names

def label_projection(labels, tstat, axis):
    """
    Project a label map along one axis: keep, for every ray, the label of the voxel having
    the largest t value. Fully vectorized with argmax / take_along_axis.
    Returns a 2D label map, 0 where the ray crosses no area.
    """
    # Only the voxels inside an area can win
    t_in_areas = np.where(labels > 0, tstat, -np.inf)
    best = np.expand_dims(np.argmax(t_in_areas, axis=axis), axis)
    projected = np.take_along_axis(labels, best, axis=axis).squeeze(axis)
    # Rays that cross no area
    projected[~np.isfinite(t_in_areas.max(axis=axis))] = 0

    return projected

def show_slice(ax, image, zooms, view, cmap, **kwargs):
    """
    imshow of a 2D image with the correct physical aspect ratio (voxels are not cubic).
    """
    aspect = zooms[view["y_axis"]] / zooms[view["x_axis"]]
    ax.imshow(image.T, origin="lower", cmap=cmap, aspect=aspect, interpolation="nearest", **kwargs)
    ax.axis("off")

    return

def region_time_courses(fmri, labels, n_regions):
    """
    Mean time course of every area, all areas at once:
    (n_regions, n_voxels) one-hot matrix  @  (n_voxels, T) time series.
    """
    flat_labels = labels.ravel()
    ts = fmri.reshape(-1, fmri.shape[-1])
    one_hot = (flat_labels[None, :] == np.arange(1, n_regions + 1)[:, None]).astype(np.float32)

    return (one_hot @ ts) / one_hot.sum(axis=1, keepdims=True)

def plot_2d_summary(fmri_dir, ideal_path, names_path, out_png):
    """
    2D figure of the activation areas:
    Top    : maximum intensity projections (MIP) of the areas in the 3 orientations,
             over the mean projection of the mean EPI ("glass brain").
    Bottom : axial slices of the thresholded t map, and the mean time course of every area
             compared with the ideal course of the task.
    """
    # Load images
    labels, zooms = load_ras(fmri_dir / "activation_labels.nii.gz", np.int16)
    tstat, _ = load_ras(fmri_dir / "task_tstat.nii.gz")
    t_thr, _ = load_ras(fmri_dir / "task_tstat_thresholded.nii.gz")
    mean_epi, _ = load_ras(fmri_dir / "fmri_mean.nii.gz")
    mask, _ = load_ras(fmri_dir / "fmri_mask.nii.gz", bool)
    fmri, _ = load_ras(fmri_dir / "fmri_preproc.nii.gz")
    keep = np.loadtxt(fmri_dir / "censor.1D").astype(bool)
    ideal = np.loadtxt(ideal_path).ravel()

    # One color and one name per area
    n_regions = int(labels.max())
    names = read_region_names(names_path, n_regions)
    colors = plt.cm.tab10(np.arange(n_regions) % 10)
    label_cmap = ListedColormap(colors)

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1], wspace=0.4)

    # Top row: MIPs of the label map
    for k, (title, view) in enumerate(VIEWS.items()):
        ax = fig.add_subplot(grid[0, 2 * k:2 * k + 2])
        background = np.where(mask, mean_epi, 0).mean(axis=view["axis"])
        show_slice(ax, background, zooms, view, "gray")
        projected = label_projection(labels, tstat, view["axis"]).astype(float)
        projected[projected == 0] = np.nan
        show_slice(ax, projected, zooms, view, label_cmap, vmin=0.5, vmax=n_regions + 0.5)
        ax.set_title(title)
    fig.legend(handles=[Patch(color=c, label=f"{i + 1}. {n}") for i, (c, n) in enumerate(zip(colors, names))],
               loc="upper center", ncol=min(n_regions, 4), fontsize=10, frameon=False)

    # Bottom left: 8 axial slices of the thresholded t map, spread over the slices containing an area
    slices = np.unique(np.nonzero(labels)[2])
    slices = slices[np.linspace(0, slices.size - 1, 8).astype(int)]
    lightbox = grid[1, :4].subgridspec(2, 4, wspace=0.02, hspace=0.05)
    t_max = np.nanmax(t_thr)
    for k, z in enumerate(slices):
        ax = fig.add_subplot(lightbox[k // 4, k % 4])
        show_slice(ax, mean_epi[:, :, z], zooms, VIEWS["Axial (seen from above)"], "gray")
        overlay = np.where(t_thr[:, :, z] > 0, t_thr[:, :, z], np.nan)
        show_slice(ax, overlay, zooms, VIEWS["Axial (seen from above)"], "hot", vmin=0, vmax=t_max)
        ax.text(2, 2, f"z = {z}", color="w", fontsize=8)

    # Bottom right: time course of every area
    ax = fig.add_subplot(grid[1, 4:])
    courses = region_time_courses(fmri, labels, n_regions)
    for i in range(n_regions):
        # % change around the mean, censored volumes are not drawn
        course = np.where(keep, courses[i], np.nan) - 100
        ax.plot(course, color=colors[i], lw=1.2, label=f"{i + 1}")
    ax.plot(ideal - ideal.mean(), "k--", lw=1.5, label="ideal")
    ax.set(xlabel="Volume (TR = 3.864 s)", ylabel="BOLD change (%)", title="Mean signal of each area")
    ax.legend(fontsize=8, ncol=4)

    fig.text(0.33, 0.48, "Axial slices of the t map, FDR thresholded (all significant voxels)", ha="center", fontsize=12)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return

def fmri_figures(fmri_dir, ideal, names=None):
    """
    Question 1 c) Figures summarizing the activation areas.

    2D figure (matplotlib, fmri_activation_2d.png)
        Top    : maximum intensity projections (MIP) of the activation areas in the 3 orientations,
                 drawn over the mean projection of the mean EPI ("glass brain"). For every
                 projection ray we show the area containing the highest t value, so that a deep
                 area is not hidden behind a superficial one.
        Bottom : axial slices of the thresholded t map, and the mean time course of every area
                 compared with the ideal course of the task.

    3D figure (MI-Brain)
        MI-Brain is a GUI, so the screenshot is taken by hand: load fmri_mean.nii.gz as the
        background and activation_labels.nii.gz (or regions/region_XX.nii.gz) on top.
        We stay in the fMRI space here: the headers of the fMRI and of the T1 do NOT share the
        same origin (the areas land outside the skull if the T1 is used without registration).
        The real registration fMRI -> T1 is done in Question 3.
    """
    fmri_dir = Path(fmri_dir)

    # 2D figure
    out_png = fmri_dir / "fmri_activation_2d.png"
    plot_2d_summary(fmri_dir, ideal, names, out_png)

    print(f"2D figure : {out_png}")
    print("3D figure : open fmri_mean.nii.gz + activation_labels.nii.gz in MI-Brain")

    return

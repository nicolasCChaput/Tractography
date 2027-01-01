"""
fmri_preprocessing.py

Question 1 a) - Preprocessing of the functional MRI with AFNI.

Overview:
As described in question 1, the data is already motion corrected therefore no volume registration needed to be done here.
The remaining problems we identified to fix before segmenting the regions in 1b were:
    - a few corrupted volumes (huge outlier counts, ex: the first volume and volume 79),
    - isolated spikes inside single voxel time series,
    - the background/skull voxels that only add noise and multiple comparisons,
    - the thermal noise of each voxel (low SNR of BOLD signal),
    - the arbitrary scale of the MR signal, which differs from voxel to voxel.

Pipeline:
The pipeline we created counts one AFNI step per step, in order, we have:
    1. 3dToutcount  : fraction of outlier voxels in every volume -> censor file (1 = keep, 0 = drop).
    2. 3dDespike    : removes the spikes of every voxel time series (L1 fit + clipping).
    3. 3dTstat + 3dAutomask : temporal mean of the kept volumes (reference image).
                              brain mask computed on that mean image.
    4. 3dBlurInMask : Gaussian smoothing, restricted to the brain so that the background
                      does not leak into the cortex at the edges.
    5. 3dTstat + 3dcalc : scaling of every voxel to percent of its own mean (mean = 100).

Note:
Slow drifts are not removed in our preprocessing pipeline.

Arguments
    --fmri (REQUIRED) : string
        Raw 4D fMRI image.
    --out_dir (REQUIRED) : string
        Output folder.
    --fwhm : float
        FWHM (mm) of the Gaussian smoothing kernel. Default 5 mm.
    --outlier_frac : float
        A volume is censored when more than this fraction of the brain voxels are outliers.

Usage example
    python main.py fmri_preprocessing `
    --fmri Data/fmri.nii.gz `
    --ideal Data/ideal.txt `
    --out_dir Results/fmri `
    --fwhm 5 `
    --outlier_frac 0.05

Authors: Nicolas Claveau-Chaput
"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from afni_utils import afni_path, run_afni


def to_afni_ranges(indices):
    """
    Write a list of volume indices with the AFNI sub-brick selector syntax.
    Ex: [0, 1, 2, 5, 6] -> "[0..2,5..6]"
    """
    # Split the list where two consecutive indices are not neighbours
    breaks = np.where(np.diff(indices) != 1)[0] + 1
    groups = np.split(np.asarray(indices), breaks)

    return "[" + ",".join(f"{g[0]}..{g[-1]}" for g in groups) + "]"

def detect_outlier_volumes(fmri, out_dir, outlier_frac, log):
    """
    Step 1 3dToutcount:
    For every volume, count the fraction of brain voxels that are outliers, after removing a cubic trend from each voxel.
    Volumes above the threshold are censored, which means they will simply be ignored by the GLM.
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dToutcount.html

    Returns the outlier fraction of every volume and a boolean array (False = censored volume)
    """
    # Call AFNI 3dToutcount
    stdout = run_afni(["3dToutcount", "-automask", "-fraction", "-polort", "3", "-legendre", afni_path(fmri)], log)

    # Values of the outlier fraction
    fractions = np.array([float(v) for v in stdout.split()])
    # Is the volume censored ? For each fraction.
    keep = fractions <= outlier_frac

    np.savetxt(out_dir / "outliers.1D", fractions, fmt="%.5f")
    np.savetxt(out_dir / "censor.1D", keep.astype(int), fmt="%d")

    return fractions, keep

def preprocess_with_afni(fmri, out_dir, keep, fwhm, log):
    """
    Steps 2 to 5 3dDespike, 3dTstat + 3dAutomask, 3dBlurInMask and 3dTstat + 3dcalc.
    Intermediate files are kept in out_dir/work.
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dDespike.html
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dTstat.html
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dAutomask.html
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dBlurInMask.html
    https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dcalc.html

    Returns a dictionary with the paths of the images (preprocessed 4D, mask, mean)
    """
    # Working directory for the intermediate files
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    # Paths of the outputs
    p = {
        "despike": work / "fmri_despike.nii.gz",
        "mean_raw": out_dir / "fmri_mean.nii.gz",
        "mask": out_dir / "fmri_mask.nii.gz",
        "blur": work / "fmri_blur.nii.gz",
        "mean_blur": work / "fmri_blur_mean.nii.gz",
        "preproc": out_dir / "fmri_preproc.nii.gz",
    }
    # Same paths converted for AFNI
    A = {k: afni_path(v) for k, v in p.items()}

    # Only the kept volumes are used to compute the means
    kept_volumes = to_afni_ranges(np.where(keep)[0])

    # 2) Despiking: each time series is fitted with a smooth curve and the points that are too far from it (> 2.5 MAD) are squashed back towards the curve
    run_afni(["3dDespike", "-overwrite", "-NEW", "-nomask", "-prefix", A["despike"], afni_path(fmri)], log)

    # 3) Mean image and brain mask. -dilate 1 grows the mask by one voxel so that no cortical voxel at the surface of the brain is lost
    run_afni(["3dTstat", "-overwrite", "-mean", "-prefix", A["mean_raw"], A["despike"] + kept_volumes], log)
    run_afni(["3dAutomask", "-overwrite", "-dilate", "1", "-prefix", A["mask"], A["mean_raw"]], log)

    # 4) Spatial smoothing inside the mask only, so the background does not leak into the cortex at the edges
    run_afni(["3dBlurInMask", "-overwrite", "-FWHM", str(fwhm), "-mask", A["mask"], "-prefix", A["blur"], A["despike"]], log)

    # 5) Scaling: value / mean * 100, so that a beta of 1 in the GLM means 1 % of BOLD change
    # min(200, .) clips aberrant values and step() removes negative/zero voxels
    run_afni(["3dTstat", "-overwrite", "-mean", "-prefix", A["mean_blur"], A["blur"] + kept_volumes], log)
    run_afni(["3dcalc", "-overwrite", "-a", A["blur"], "-b", A["mean_blur"], "-c", A["mask"],
              "-expr", "c * min(200, a/b*100) * step(a) * step(b)",
              "-datum", "float", "-prefix", A["preproc"]], log)

    return p

def temporal_snr(data, mask, keep):
    """
    tSNR = temporal mean / temporal standard deviation, for the brain voxels and the kept volumes only.
    A linear trend is removed first so that slow drifts are not counted as noise.
    """
    ts = data[mask][:, keep]                            # (n_voxels, n_kept)
    t = np.arange(ts.shape[1])

    # Fit a line to every voxel at once and keep the residuals
    design = np.column_stack([np.ones_like(t), t])
    beta = np.linalg.lstsq(design, ts.T, rcond=None)[0]
    residuals = ts - (design @ beta).T

    return ts.mean(axis=1) / np.maximum(residuals.std(axis=1), 1e-6)

def plot_preprocessing(fmri, paths, ideal_path, fractions, keep, outlier_frac, fwhm, out_png):
    """
    Save the figures of the different steps:
        (a) outlier fraction of every volume and the censored volumes,
        (b) mean image with the brain mask contour,
        (c) time series of the voxel best correlated with the task, before and after,
        (d) tSNR distribution before and after the preprocessing.
    """
    # Load images
    raw = nib.load(fmri).get_fdata(dtype=np.float32)
    pre = nib.load(paths["preproc"]).get_fdata(dtype=np.float32)
    mean_img = nib.load(paths["mean_raw"]).get_fdata()
    mask = nib.load(paths["mask"]).get_fdata() > 0
    ideal = np.loadtxt(ideal_path).ravel()

    # Correlation of every brain voxel with the ideal course (kept volumes only)
    ts = pre[mask][:, keep]
    ts_c = ts - ts.mean(axis=1, keepdims=True)
    id_c = ideal[keep] - ideal[keep].mean()
    r = ts_c @ id_c / (np.linalg.norm(ts_c, axis=1) * np.linalg.norm(id_c) + 1e-12)
    best = tuple(int(v) for v in np.argwhere(mask)[np.argmax(r)])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # (a) Outlier fraction per volume
    ax = axes[0, 0]
    ax.plot(fractions, color="k", lw=1)
    ax.axhline(outlier_frac, color="r", ls="--", label=f"threshold = {outlier_frac}")
    ax.scatter(np.where(~keep)[0], fractions[~keep], color="r", zorder=3, label="censored volumes")
    ax.set(xlabel="Volume (TR)", ylabel="Fraction of outlier voxels",
           title="(a) 3dToutcount : outlier fraction per volume")
    ax.legend()

    # (b) Mean image and brain mask
    ax = axes[0, 1]
    z = best[2]
    ax.imshow(mean_img[:, :, z].T, cmap="gray", origin="lower")
    ax.contour(mask[:, :, z].T, levels=[0.5], colors="c", linewidths=1)
    ax.plot(best[0], best[1], "r+", ms=12)
    ax.set(title=f"(b) Mean image + brain mask (axial z={z})\n+ = voxel shown in (c)")
    ax.axis("off")

    # (c) Time series of the best voxel, before and after
    ax = axes[1, 0]
    raw_ts = raw[best] / raw[best][keep].mean() * 100
    ax.plot(raw_ts, color="0.6", lw=1, label="raw (scaled to mean 100)")
    ax.plot(pre[best], color="b", lw=1.5, label="preprocessed")
    scaled_ideal = pre[best][keep].mean() + ideal * pre[best][keep].std() * 2
    ax.plot(scaled_ideal, color="r", ls="--", lw=1, label="ideal.txt (rescaled)")
    ax.set(xlabel="Volume (TR)", ylabel="Signal (% of mean)",
           title=f"(c) Voxel {best}, r = {r.max():.2f} with the task")
    ax.legend(fontsize=8)

    # (d) tSNR before and after
    ax = axes[1, 1]
    tsnr_raw = temporal_snr(raw, mask, keep)
    tsnr_pre = temporal_snr(pre, mask, keep)
    bins = np.linspace(0, np.percentile(tsnr_pre, 99), 60)
    ax.hist(tsnr_raw, bins=bins, alpha=0.6, label=f"raw (median {np.median(tsnr_raw):.0f})")
    ax.hist(tsnr_pre, bins=bins, alpha=0.6,
            label=f"despike + blur {fwhm:g} mm (median {np.median(tsnr_pre):.0f})")
    ax.set(xlabel="tSNR", ylabel="Number of brain voxels", title="(d) Temporal SNR")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return

def fmri_preprocessing(fmri, ideal, out_dir, fwhm=5.0, outlier_frac=0.05):
    """
    Question 1 a) Preprocessing of the functional MRI with AFNI.

    The data is already motion corrected, so no volume registration is done here.
    The remaining problems to fix before segmenting the regions in 1b are:
        - a few corrupted volumes (huge outlier counts, ex: the first volume and volume 79),
        - isolated spikes inside single voxel time series,
        - the background/skull voxels that only add noise and multiple comparisons,
        - the thermal noise of each voxel (low SNR of BOLD signal),
        - the arbitrary scale of the MR signal, which differs from voxel to voxel.

    Pipeline, one AFNI step per problem, in order:
        1. 3dToutcount            : fraction of outlier voxels in every volume -> censor file (1 = keep, 0 = drop)
        2. 3dDespike              : removes the spikes of every voxel time series (L1 fit + clipping)
        3. 3dTstat + 3dAutomask   : temporal mean of the kept volumes and brain mask computed on it
        4. 3dBlurInMask           : Gaussian smoothing (FWHM in mm), restricted to the brain
        5. 3dTstat + 3dcalc       : scaling of every voxel to percent of its own mean (mean = 100)

    Slow drifts are NOT removed here.
    A volume is censored when more than outlier_frac of the brain voxels are outliers.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Log of every AFNI command, new log for every run
    log = out_dir / "afni_commands_preprocessing.log"
    open(log, "w").close()

    # Step 1
    fractions, keep = detect_outlier_volumes(fmri, out_dir, outlier_frac, log)
    print(f"Censored volumes: {np.where(~keep)[0].tolist()} ({(~keep).sum()} / {keep.size})")

    # Steps 2 to 5
    paths = preprocess_with_afni(fmri, out_dir, keep, fwhm, log)

    # Figure
    out_png = out_dir / "fmri_preprocessing.png"
    plot_preprocessing(fmri, paths, ideal, fractions, keep, outlier_frac, fwhm, out_png)

    print(f"Preprocessed fMRI : {paths['preproc']}")
    print(f"Figure            : {out_png}")
    print(f"AFNI commands     : {log}")

    return

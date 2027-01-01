"""
fmri_activation.py

Question 1 b) - Segmentation of the most important activation areas.

Overview:
Starting from the preprocessed fMRI of question 1a, we look for the voxels whose signal follows the task
(ideal time course), then group them into activation areas.
We only look for positive activation, i.e. the BOLD signal goes UP during the task.

Pipeline:
    1. 3dDeconvolve : voxel-wise GLM, y = beta * ideal + (Legendre polynomials of order 0..P) + noise.
                      The polynomials model the baseline and the slow drifts, P = 1 + floor(duration / 150 s)
                      (AFNI "-polort A" rule, here P = 3 for 328 s). Censored volumes are ignored.
                      Because the data was scaled to a mean of 100, beta is directly a % of BOLD signal change.
                      The signed square root of R^2 is the (partial) correlation between the voxel and the task.
    2. FDR threshold : the t map is converted into one-sided p-values, then the Benjamini-Hochberg
                       procedure controls the false discovery rate at q. About 30 000 brain voxels are
                       tested, so without a correction ~30 voxels would pass p < 0.001 by pure chance.
    3. Segmentation : the significant voxels are grouped in connected components (18-connectivity:
                      faces + edges). Small clusters (noise or vessels) and clusters lying on the edge
                      of the brain (eye/sinus artifacts) are removed. The largest remaining ones are
                      the activation areas.

Outputs (in fmri_dir):
    glm_stats.nii.gz, task_beta.nii.gz, task_tstat.nii.gz, task_corr.nii.gz,
    task_tstat_thresholded.nii.gz, activation_labels.nii.gz, regions/region_XX.nii.gz,
    activation_regions.csv, threshold.txt, afni_commands_activation.log

Arguments
    --fmri_dir (REQUIRED) : string
        Output folder of fmri_preprocessing (contains fmri_preproc.nii.gz, fmri_mask.nii.gz, censor.1D).
    --ideal (REQUIRED) : string
        Ideal time course of the task, used as the regressor of the GLM.
    --q : float
        False discovery rate of the Benjamini-Hochberg correction. Default 0.001.
    --min_voxels : int
        Clusters smaller than this are removed. Default 20.
    --max_regions : int
        Maximum number of activation areas kept. Default 8.

Usage example (from the Code folder)
    python main.py fmri_activation `
    --fmri_dir ../Results/fmri `
    --ideal ../Data/ideal.txt `
    --q 0.001 `
    --min_voxels 20 `
    --max_regions 8

Authors: Nicolas Claveau-Chaput
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from scipy import stats
from scipy.ndimage import label, generate_binary_structure, center_of_mass, binary_erosion
from afni_utils import afni_path, run_afni


def run_glm(fmri_dir, ideal, log):
    """
    Step 1 voxel-wise GLM with 3dDeconvolve.
    Returns a dictionary with the 3D maps "beta", "tstat", "corr" and the "dof" of the t statistic.
    """
    # Inputs from the preprocessing (1a) and outputs of the GLM
    preproc = fmri_dir / "fmri_preproc.nii.gz"
    mask = fmri_dir / "fmri_mask.nii.gz"
    censor = fmri_dir / "censor.1D"
    stats_file = fmri_dir / "glm_stats.nii.gz"
    xmat = fmri_dir / "glm_design.xmat.1D"

    run_afni(["3dDeconvolve", "-overwrite",
              "-input", afni_path(preproc),
              "-mask", afni_path(mask),
              "-censor", afni_path(censor),
              "-polort", "A",                                  # drift model chosen by AFNI's rule
              "-num_stimts", "1",
              "-stim_file", "1", afni_path(ideal), "-stim_label", "1", "Task",
              "-tout", "-rout",                                # t stats and R^2 for each regressor
              "-x1D", afni_path(xmat),
              "-fitts", afni_path(fmri_dir / "glm_fitts.nii.gz"),
              "-errts", afni_path(fmri_dir / "glm_errts.nii.gz"),
              "-bucket", afni_path(stats_file)], log)

    # Sub-brick labels, ex: "Full_R^2|Full_Fstat|Task#0_Coef|Task#0_Tstat|Task_R^2|Task_Fstat"
    labels = run_afni(["3dinfo", "-label", afni_path(stats_file)], log).strip().split("|")
    bucket = nib.load(stats_file)
    data = bucket.get_fdata(dtype=np.float32).squeeze()   # AFNI stores the buckets in the 5th dim

    beta = data[..., labels.index("Task#0_Coef")]
    tstat = data[..., labels.index("Task#0_Tstat")]
    r2 = data[..., labels.index("Task_R^2")]

    # Degrees of freedom = kept volumes - number of columns of the design matrix
    n_kept = int(np.loadtxt(censor).sum())
    n_columns = np.loadtxt(xmat, comments="#", ndmin=2).shape[1]
    dof = n_kept - n_columns

    # The signed square root of R^2 is the partial correlation between the voxel and the task
    return {"beta": beta, "tstat": tstat, "corr": np.sign(tstat) * np.sqrt(np.clip(r2, 0, 1)),
            "dof": dof, "affine": bucket.affine, "n_columns": n_columns}

def fdr_threshold(tstat, mask, dof, q):
    """
    Step 2 one-sided Benjamini-Hochberg FDR on the t map.
    Returns the 3D boolean map of the significant voxels and the smallest t value that
    survives the correction (inf if none survives).
    """
    # One-sided p-values: positive activation only
    p = stats.t.sf(tstat[mask], dof)
    m = p.size
    p_sorted = np.sort(p)

    # Largest k such that p_(k) <= q * k / m
    passing = np.nonzero(p_sorted <= q * np.arange(1, m + 1) / m)[0]
    if passing.size == 0:
        return np.zeros_like(mask), np.inf

    p_critical = p_sorted[passing[-1]]
    significant = np.zeros_like(mask)
    significant[mask] = p <= p_critical

    return significant, stats.t.isf(p_critical, dof)

def segment_regions(significant, mask, min_voxels, max_regions, max_border_frac=0.5):
    """
    Step 3 connected components of the significant voxels, sorted by size.

    Clusters lying mostly on the edge of the brain mask (outer 2 voxels, ~7 mm) are rejected:
    at the edge, the signal is dominated by eye movements, sinus susceptibility and partial
    volume with the background, not by neuronal activity.

    Returns a 3D label map: 0 = background, 1 = largest activation area, 2 = second largest, ...
    """
    # 18-connectivity: faces + edges
    components, n = label(significant, structure=generate_binary_structure(3, 2))
    sizes = np.bincount(components.ravel(), minlength=n + 1)
    sizes[0] = 0                                           # background

    # Fraction of every component that falls in the border of the mask
    border = mask & ~binary_erosion(mask, iterations=2)
    border_frac = np.bincount(components[border], minlength=n + 1) / np.maximum(sizes, 1)
    rejected = np.nonzero((sizes >= min_voxels) & (border_frac > max_border_frac))[0]
    if rejected.size:
        print(f"Rejected edge clusters (size in voxels): {sizes[rejected].tolist()}")

    # Component ids, largest first, without the small and the edge clusters
    order = np.argsort(sizes)[::-1]
    valid = (sizes[order] >= min_voxels) & (border_frac[order] <= max_border_frac)
    order = order[valid][:max_regions]

    # Lookup table: old component id -> new label (0 for the removed components)
    lut = np.zeros(n + 1, dtype=np.int16)
    lut[order] = np.arange(1, order.size + 1)

    return lut[components]

def describe_regions(labels, glm, mask, voxel_volume):
    """
    Table with the size, the peak and the position of every activation area.
    Positions are in scanner millimetres (RAS: +x = right, +y = anterior, +z = superior).
    """
    affine = glm["affine"]
    brain_center = affine[:3, :3] @ np.array(center_of_mass(mask)) + affine[:3, 3]
    ids = np.arange(1, labels.max() + 1)

    # Centroid of every area, voxel coordinates -> mm
    centroids_vox = np.array(center_of_mass(labels > 0, labels, ids)).reshape(-1, 3)
    centroids_mm = centroids_vox @ affine[:3, :3].T + affine[:3, 3]

    rows = []
    for i, c_mm in zip(ids, centroids_mm):
        region = labels == i
        # Peak = voxel with the highest t inside the area
        t_in = np.where(region, glm["tstat"], -np.inf)
        peak_vox = np.unravel_index(np.argmax(t_in), labels.shape)
        # Side of the brain, with a margin of 8 mm around the center
        dx = c_mm[0] - brain_center[0]
        side = "Right" if dx > 8 else "Left" if dx < -8 else "Midline"
        rows.append({
            "label": i,
            "n_voxels": int(region.sum()),
            "volume_mm3": float(region.sum() * voxel_volume),
            "peak_t": float(glm["tstat"][peak_vox]),
            "peak_r": float(glm["corr"][peak_vox]),
            "mean_beta_pct": float(glm["beta"][region].mean()),
            "peak_voxel": "/".join(map(str, peak_vox)),
            "centroid_x_mm": c_mm[0], "centroid_y_mm": c_mm[1], "centroid_z_mm": c_mm[2],
            "side": side,
        })

    return rows

def save_results(fmri_dir, glm, significant, labels, rows):
    """
    Write the maps, one mask per area and the table.
    """
    affine = glm["affine"]

    def save(array, name, dtype=np.float32):
        nib.save(nib.Nifti1Image(array.astype(dtype), affine), fmri_dir / name)

    # Maps
    save(glm["beta"], "task_beta.nii.gz")
    save(glm["tstat"], "task_tstat.nii.gz")
    save(glm["corr"], "task_corr.nii.gz")
    save(glm["tstat"] * significant, "task_tstat_thresholded.nii.gz")
    save(labels, "activation_labels.nii.gz", np.int16)

    # One mask per area
    (fmri_dir / "regions").mkdir(parents=True, exist_ok=True)
    for row in rows:
        save(labels == row["label"], Path("regions") / f"region_{row['label']:02d}.nii.gz", np.uint8)

    # Table
    header = list(rows[0].keys()) if rows else ["label"]
    with open(fmri_dir / "activation_regions.csv", "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(f"{row[h]:.2f}" if isinstance(row[h], float) else str(row[h])
                             for h in header) + "\n")

    return

def fmri_activation(fmri_dir, ideal, q=0.001, min_voxels=20, max_regions=8):
    """
    Question 1 b) Segmentation of the most important activation areas.

    1. GLM (AFNI 3dDeconvolve). Every voxel time series y is modeled as
           y = beta * ideal + (Legendre polynomials of order 0..P) + noise
       The polynomials model the baseline and the slow scanner drifts, P = 1 + floor(duration / 150 s)
       (AFNI "-polort A" rule, here P = 3 for 328 s). Censored volumes are ignored.
       Because the data was scaled to a mean of 100, beta is directly a % of BOLD signal change.
       Outputs: beta, t statistic and R^2 of the task regressor. The signed square root of
       R^2 is the (partial) correlation between the voxel and the task, once the drifts are removed.

    2. Statistical threshold (numpy / scipy). The t map is converted into one-sided p-values
       (we only look for positive activation, i.e. the BOLD signal goes UP during the task),
       then the Benjamini-Hochberg procedure controls the false discovery rate at q.
       About 30 000 brain voxels are tested, so without a correction ~30 voxels would pass
       p < 0.001 by pure chance.

    3. Segmentation (scipy.ndimage). The significant voxels are grouped in connected
       components (18-connectivity: faces + edges). Small clusters are removed (they are
       most likely noise or vessels), as well as clusters lying on the edge of the brain
       (eye/sinus artifacts). The largest remaining ones are the activation areas.

    Outputs (in fmri_dir):
    glm_stats.nii.gz, task_beta.nii.gz, task_tstat.nii.gz, task_corr.nii.gz,
    task_tstat_thresholded.nii.gz, activation_labels.nii.gz, regions/region_XX.nii.gz,
    activation_regions.csv, threshold.txt, afni_commands_activation.log
    """
    fmri_dir = Path(fmri_dir)

    # Log of every AFNI command, new log for every run
    log = fmri_dir / "afni_commands_activation.log"
    open(log, "w").close()

    # Step 1
    glm = run_glm(fmri_dir, ideal, log)

    # Brain mask from the preprocessing
    mask_img = nib.load(fmri_dir / "fmri_mask.nii.gz")
    mask = mask_img.get_fdata() > 0
    voxel_volume = float(np.prod(mask_img.header.get_zooms()[:3]))

    # Steps 2 and 3
    significant, t_critical = fdr_threshold(glm["tstat"], mask, glm["dof"], q)
    labels = segment_regions(significant, mask, min_voxels, max_regions)
    rows = describe_regions(labels, glm, mask, voxel_volume)
    save_results(fmri_dir, glm, significant, labels, rows)

    # Threshold used, kept for the figures of 1 c)
    with open(fmri_dir / "threshold.txt", "w") as f:
        f.write(f"q_fdr {q}\ndof {glm['dof']}\nt_critical {t_critical:.4f}\n"
                f"r_critical {t_critical / np.sqrt(t_critical**2 + glm['dof']):.4f}\n")

    print(f"GLM: {glm['n_columns']} regressors, {glm['dof']} degrees of freedom")
    print(f"FDR q = {q}: t > {t_critical:.2f}, {int(significant.sum())} significant voxels")
    print(f"{len(rows)} activation areas of at least {min_voxels} voxels:")
    for row in rows:
        print(f"  #{row['label']}: {row['n_voxels']:4d} voxels, peak t = {row['peak_t']:5.1f}, "
              f"peak r = {row['peak_r']:.2f}, {row['side']}, centroid (mm) = "
              f"({row['centroid_x_mm']:.0f}, {row['centroid_y_mm']:.0f}, {row['centroid_z_mm']:.0f})")

    return

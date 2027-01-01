import os

import ants
import nibabel as nib
import numpy as np
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from nibabel.affines import apply_affine

def fusion(fmri_mean_path, dwi_path, t1_path, labels_path, tractogram_path, out_dir, fmri_mask_path=None, names_path=None):
    """
    Register the fMRI activation areas into dMRI space and find which
    areas are connected by at least one streamline. 
    I.e. at least one streamline passes through and does not necessarily end in each region.
    
    Author: Thomas Alexandre
    """
    os.makedirs(out_dir, exist_ok=True)

    # Step 1: b0 (first volume) as dMRI reference
    dwi = nib.load(dwi_path)
    b0_path = os.path.join(out_dir, 'b0.nii.gz')
    nib.save(nib.Nifti1Image(dwi.get_fdata(dtype=np.float32)[..., 0], dwi.affine), b0_path)
    b0 = ants.image_read(b0_path)
    t1 = ants.image_read(t1_path)
    fmri_mean = ants.image_read(fmri_mean_path)
    fmri_mask = ants.image_read(fmri_mask_path) if fmri_mask_path else None

    # Step 2: rigid registrations (mutual information): T1 -> dMRI, fMRI -> T1
    t1_to_dwi = ants.registration(fixed=b0, moving=t1, type_of_transform='Rigid', aff_metric='mattes')
    fmri_to_t1 = ants.registration(fixed=t1, moving=fmri_mean, type_of_transform='Rigid', aff_metric='mattes', moving_mask=fmri_mask)
    ants.image_write(t1_to_dwi['warpedmovout'], os.path.join(out_dir, 't1_in_dwi.nii.gz'))

    # Step 3: activation labels fMRI -> dMRI in one resampling
    # (last transform is applied first: fMRI -> T1, then T1 -> dMRI)
    labels_img = ants.apply_transforms(fixed=b0, moving=ants.image_read(labels_path), transformlist=t1_to_dwi['fwdtransforms'] + fmri_to_t1['fwdtransforms'], interpolator='genericLabel')
    labels_path_dwi = os.path.join(out_dir, 'labels_in_dwi.nii.gz')
    ants.image_write(labels_img, labels_path_dwi)
    labels_nib = nib.load(labels_path_dwi)
    labels = np.rint(labels_nib.get_fdata()).astype(int)

    # Step 4: area under the two endpoints of every streamline
    tractogram = load_tractogram(tractogram_path, dwi_path)

    streamlines = tractogram.streamlines

    
    # Every point of every streamline, and which streamline each point belongs to
    points = streamlines.get_data()
    streamline_id = np.repeat(np.arange(len(streamlines)), streamlines._lengths)

    # The affine converts voxel -> mm, its inverse converts mm -> voxel
    mm_to_voxel = np.linalg.inv(labels_nib.affine)
    voxels = np.rint(apply_affine(mm_to_voxel, points)).astype(int)

    # Area under every point (0 = no area, and for points outside the image)
    max_index = np.array(labels.shape) - 1
    inside = np.all((voxels >= 0) & (voxels <= max_index), axis=1)
    point_area = np.zeros(len(points), dtype=int)
    point_area[inside] = labels[voxels[inside, 0], voxels[inside, 1], voxels[inside, 2]]

    # touches[s, a] is True if streamline s passes through area a at least once
    touches = np.zeros((len(streamlines), labels.max() + 1), dtype=bool)
    touches[streamline_id, point_area] = True

    # Step 5: for every pair of zones, find the streamlines connecting them
    n_areas = labels.max()
    names = (open(names_path).read().splitlines() if names_path
             else [f'area {i}' for i in range(1, n_areas + 1)])

    for a in range(1, n_areas + 1):
        for b in range(a + 1, n_areas + 1):
            connection = touches[:, a] & touches[:, b]
            # How many connections
            count = np.sum(connection)

            if count > 0:
                bundle = StatefulTractogram.from_sft(tractogram.streamlines[connection], tractogram)
                save_tractogram(bundle, os.path.join(out_dir, f'bundle_{a}_{b}.trk'))
                print(f'{names[a - 1]} <-> {names[b - 1]}: {count} streamlines')


import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

"""
Visualization logic created by Claude. 
We think that the visualization part of the project is not a core learning competency as opposed to the previous transforations and calculations. 
"""

# One distinct colour per activation area (RGB 0-255), reused if there are more areas
PALETTE = np.array([[240, 120, 220],   # pink
                    [245, 150, 40],    # orange
                    [50, 170, 210],    # cyan
                    [140, 230, 130],   # light green
                    [40, 60, 220],     # blue
                    [30, 130, 40],     # dark green
                    [150, 80, 200],    # purple
                    [230, 50, 50]],    # red
                   dtype=np.uint8)


def export_label_surfaces(labels_path, out_dir, names_path=None, blocky=True, smoothing=1.0):
    """Save every activation area of a label map as a 3D surface (.vtk) for MI-Brain.
    Vertices are written in world coordinates (LPS, the convention MI-Brain uses for surfaces)."""
    os.makedirs(out_dir, exist_ok=True)
    img = nib.load(labels_path)
    labels = np.rint(img.get_fdata()).astype(int)
    n = labels.max()
    names = (open(names_path).read().splitlines() if names_path
             else [f'area_{i}' for i in range(1, n + 1)])

    paths, legend = [], []
    for label in range(1, n + 1):
        if blocky:
            # One square face per exposed voxel side: the "lego" look of voxel ROIs
            verts, faces = voxel_mesh(labels == label)
        else:
            # Smooth the binary mask, then extract the 0.5 iso-surface
            mask = gaussian_filter((labels == label).astype(np.float32), smoothing)
            if mask.max() < 0.5:
                continue
            verts, faces, _, _ = marching_cubes(np.pad(mask, 1), level=0.5)
            verts -= 1                                         # undo the padding
        if len(faces) == 0:
            continue
        if np.linalg.det(img.affine[:3, :3]) < 0:
            faces = faces[:, ::-1]                             # keep normals pointing outwards
        world = verts @ img.affine[:3, :3].T + img.affine[:3, 3]  # voxel -> RAS mm
        world[:, :2] *= -1                                     # RAS -> LPS

        name = names[label - 1].strip().replace(' ', '_')
        color = PALETTE[(label - 1) % len(PALETTE)]
        polydata = make_polydata(world, faces, color)
        path = os.path.join(out_dir, f'surface_{label:02d}_{name}')
        write_surface(polydata, path)
        paths.append(path + '.vtk')
        legend.append(f'{label}\t{name}\t{color[0]} {color[1]} {color[2]}')
    with open(os.path.join(out_dir, 'colors.txt'), 'w') as f:
        f.write('label\tname\tRGB\n' + '\n'.join(legend) + '\n')
    return paths


def voxel_mesh(mask):
    """Triangle mesh of the outer faces of the voxels in a 3D mask (vectorized).
    Vertices are in voxel coordinates, voxel centers on integer indices."""
    padded = np.pad(mask, 1)
    verts, faces = [], []
    n_verts = 0
    for axis, (b, c) in ((0, (1, 2)), (1, (2, 0)), (2, (0, 1))):
        for direction in (-1, 1):
            neighbour = np.roll(padded, -direction, axis=axis)
            centers = np.argwhere(padded & ~neighbour) - 1     # undo the padding
            if len(centers) == 0:
                continue
            face_center = centers.astype(np.float32)
            face_center[:, axis] += 0.5 * direction
            corners = []
            for db, dc in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                corner = face_center.copy()
                corner[:, b] += db
                corner[:, c] += dc
                corners.append(corner)
            if direction < 0:
                corners = corners[::-1]                        # outward normal
            quad = np.stack(corners, axis=1).reshape(-1, 3)
            idx = n_verts + 4 * np.arange(len(centers))[:, None]
            faces.append(np.vstack([idx + [0, 1, 2], idx + [0, 2, 3]]))
            verts.append(quad)
            n_verts += len(quad)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    return np.vstack(verts), np.vstack(faces)


def make_polydata(points, faces, color):
    """Build a VTK surface (with normals for shading) from vertices and triangles,
    every vertex carrying the area's RGB colour."""
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points.astype(np.float32), deep=True))
    polydata.SetPoints(vtk_points)
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    triangles = vtk.vtkCellArray()
    triangles.SetCells(len(faces), numpy_to_vtkIdTypeArray(cells, deep=True))
    polydata.SetPolys(triangles)
    rgb = numpy_to_vtk(np.tile(color, (len(points), 1)), deep=True)
    rgb.SetName('RGB')
    polydata.GetPointData().SetScalars(rgb)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.Update()
    return normals.GetOutput()


def write_surface(polydata, path):
    """Save as old-style .vtk (version 4.2, readable by older VTK such as MI-Brain's)."""
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(path + '.vtk')
    writer.SetInputData(polydata)
    writer.SetFileVersion(42)
    writer.SetFileTypeToBinary()
    writer.Write()
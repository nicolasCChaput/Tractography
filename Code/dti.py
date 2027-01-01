import numpy as np
import nibabel as nib
from pathlib import Path
from dipy.denoise.nlmeans import nlmeans
from dipy.denoise.noise_estimate import estimate_sigma
from dipy.io.stateful_tractogram import StatefulTractogram, Space
from dipy.io.streamline import save_tractogram
import ants
import antspynet

"""
Author: Thomas Alexandre
"""


def tensor_estimation():
    """
    Une estimation des tenseurs par la méthode des moindres carrés.
    statistical and mathematical technique used to fit a curve or line 
    to data by minimizing the sum of the squared differences (residuals) between observed values 
    and predicted values.
    Sauvegardez vos tenseurs comme un fichier nifti, puis visualisez-les pour vous assurer qu'il n'y a
    pas d'erreur.

    Data In looks like:
    ************************************************
    Image name:          "dmri.nii"
    ************************************************
    Dimensions:        128 x 128 x 60 x 65
    Voxel size:        2 x 2 x 2.6 x 0
    Data strides:      [ 1 2 3 4 ]
    Format:            NIfTI-1.1
    Data type:         signed 16 bit integer (little endian)
    Intensity scaling: offset = 0, multiplier = 1
    Transform:                    1           0           0      -132.7
                                    0           1           0      -108.9
                                    0           0           1      -70.74
    comments:          TEST KEVIN MARIANN
                        study: KEVIN-RECHERCHE BOLD; DOB: 04/10/1983; DOS: 22/11/2011 18:58:58


    Data Out looks like:
    un fichier 4D (x, y, z, 6) où la 4e dimension contient les 6
    coefficients du tenseur sous la forme : [D11, D22, D33, D12, D13, D23]3, ou autrement dit,
    [Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]
    """
    #
    # LOAD DATA and b-values, b-vectors
    # (nibabel will do this for you for the Nifti)
    image = nib.load(Path('../Data/dmri.nii'))
    data = image.get_fdata()
    #print("dmri data:", data)
    # (b-values and b-vectors are text files) , delimiter='	'
    # b-values and b-vecs into np array
    b_vecs_vals = np.loadtxt(Path('../Data/gradient_directions_b-values.txt'))
    #print("b values data:", b_vecs_vals)
    #print("B vec shape", b_vecs_vals.shape)
    bvals = b_vecs_vals[:, 3]

    #Denoise the data with nlmeans from DIPY
    # sigma = estimate_sigma(data, N=1)
    # data = nlmeans(data, sigma=sigma, patch_radius=1, block_radius=2, rician=True)

    # Use brain mask to filter out background noise
    t1 = ants.image_read("../Data/T1.nii.gz")
    prob = antspynet.brain_extraction(t1, modality="t1")
    mask = ants.threshold_image(prob, 0.5, 1.0, 1, 0)
    mask.to_file("T1_brain_mask.nii.gz")

    dwi_ants = ants.image_read("../Data/dmri.nii")
    b0 = ants.slice_image(dwi_ants, axis=3, idx=0)

    # Register the skull-stripped T1 to the b0
    reg = ants.registration(fixed=b0, moving=t1 * mask, type_of_transform="Rigid")

    # Move the T1 mask into diffusion space
    dwi_mask = ants.apply_transforms(fixed=b0, moving=mask, transformlist=reg["fwdtransforms"], interpolator="nearestNeighbor")
    dwi_mask.to_file("dwi_brain_mask.nii.gz")

    # Apply it to every gradient volume
    dwi_mask = dwi_mask.numpy().astype(bool)
    data = data * dwi_mask[..., None]

    #print(np.unique(bvals))
    #
    # Compute tensors and FA/ADC
    #  - tensor fit
    #  - SVD  -> eigen values -> FA/AD
    #

    #print("data shape", data.shape)

    # X from the class notes  -1/b [ln(S(g⁻1)/S0)...ln(S(g^N)/S0)]^T
    # b is the number of gradient directions in this case b = 65
    # S0 is the signal from the volume 1
    # if s0 is 0 then set X at that point to zero
    # Using S0 > 0 let a lot of noise through this threshold helps with removing background noise
    # the threshold was chosen so that a minimum amount of information could be lost there is therefore still bacground noise
    S0 = data[:,:,:,:1]
    S = data[:,:,:,1:]
    # Ensure that we don't divide by zero and that we have real outputs
    ratio = np.clip(S / np.where(S0 > 0, S0, np.inf), 1e-6, 1.0)
    X = np.where(S0 > 0, (-1/1000) * np.log(ratio), 0)

    # B from the class notes [b^{i}_xx 2b^{i}_xy 2b^{i}_xz b^{i}_yy 2b^{i}_yz b^{i}_zz]
    # rules for the reconstruction of b values that are duplicated from the symmetry ex: xy and yx are doubled and every value in a row is to the Nth of that rows index
    # this comes solving for the definition of B from S(b, g) = S0 e^{-bg^T D g }
    dw = b_vecs_vals[:, 3] > 0
    gx, gy, gz = b_vecs_vals[dw, :3].T

    B = np.column_stack([gx*gx, 2*gx*gy, 2*gx*gz, gy*gy, 2*gy*gz, gz*gz])

    # The tensor fit is found from doing the least-squares solution using the pseudo-inverse
    # D = (B^T B)^{-1} B^T X
    #D = np.linalg.inv((np.transpose(B) @ B)) @ np.transpose(B) @ X
    X_flat = X.reshape(-1, 64)                          # (128*128*60, 64): one row per voxel
    D_flat = X_flat @ np.linalg.pinv(B).T               # (n_voxels, 6)
    D = D_flat.reshape(*data.shape[:3], 6)              # back to (128, 128, 60, 6)
    #print("D:", D)

    # Put in the right order for MRtrix
    D = D[..., [0, 3, 5, 1, 2, 4]]

    #Save to Results
    nib.save(nib.Nifti1Image(D.astype(np.float32), image.affine), Path('../Results/tensors.nii.gz'))

    return

def information_from_tensor():
    """
    Directions principales (peaks). Visualisez-les dans MI-Brain.
    Estimez les cartes de FA et d'ADC. Illustrez-les. Quelles sont les unités de la FA et de l'ADC?
    (Bonus : 2 pts) : Calculez et affichez la carte RGB.
    """
    #Load image
    image = nib.load(Path('../Results/tensors.nii.gz'))
    D = image.get_fdata()

    # FA map
    # Extract the diffusion tensor from how its displayed for mrtrix to how its used for computation
    Dxx = D[..., 0]
    Dyy = D[..., 1]
    Dzz = D[..., 2]
    Dxy = D[..., 3]
    Dxz = D[..., 4]
    Dyz = D[..., 5]

    # Diffusion tensor in 3x3 matrix for decomposition into eigenvalues and eigenvectors
    D_3x3 = np.stack([
        np.stack([Dxx, Dxy, Dxz], axis=-1),
        np.stack([Dxy, Dyy, Dyz], axis=-1),
        np.stack([Dxz, Dyz, Dzz], axis=-1),
    ], axis=-2)

    # Eigenvalues (smallest first) and eigenvectors (as columns)
    evals, evecs = np.linalg.eigh(D_3x3)
    l1 = evals[..., 0]
    l2 = evals[..., 1]
    l3 = evals[..., 2]

    # Only keep the principle directions i.e. the last vectors returned from np.linalg.eigh
    e1 = evecs[..., :, 2].copy()

    nib.save(nib.Nifti1Image(e1.astype(np.float32), image.affine),Path('../Results/principal_direction.nii.gz'))

    # FA = sqrt(1/2) * sqrt((l1-l2)² + (l2-l3)² + (l3-l1)²) / sqrt(l1² + l2² + l3²)
    numerator   = np.sqrt((l1 - l2)**2 + (l2 - l3)**2 + (l3 - l1)**2)
    denominator = np.sqrt(l1**2 + l2**2 + l3**2)

    with np.errstate(divide='ignore', invalid='ignore'):
        FA = np.where(denominator > 0, np.sqrt(0.5) * numerator / denominator, 0)
    # Ensure a good range
    FA = np.clip(FA, 0, 1)

    # ADC (mean diffusivity) = average of the eigenvalues
    ADC = (l1 + l2 + l3) / 3

    # Save as NIfTI maps
    nib.save(nib.Nifti1Image(FA.astype(np.float32), image.affine), Path('../Results/FA.nii.gz'))
    nib.save(nib.Nifti1Image(ADC.astype(np.float32), image.affine), Path('../Results/ADC.nii.gz'))

    print("FA shape:", FA.shape, "center voxel FA:", FA[64, 64, 30])
    print("center voxel ADC:", ADC[64, 64, 30])

    return evals, evecs, FA

def deterministic_tracking(number_of_seeds,fa_threshold, step_size, angular_constraint):
    """
    Tracking deterministe sur la direction principale -> eigen vector1
    Save streamlines in a .trk format or .tck format to visualize in MI-Brain
    """
    # Get diffusion tensor data: what we are tracking on, deterministic tracking only follows the principle direction
    direction_image = nib.load(Path('../Results/principal_direction.nii.gz'))
    principle_direction_data = direction_image.get_fdata()
    voxel_size = np.array(direction_image.header.get_zooms()[:3])
    #Du slide de quoi a-t-on besoin
    #tracking_mask
    #get tracking mask from applying a seuil sur la FA (not specific but good enough for now) généralement FA > 0.1 try FA > 0.15 and FA > 0.2
    FA_map = nib.load(Path('../Results/FA.nii.gz'))
    FA_map = FA_map.get_fdata()
    tracking_mask = np.where(FA_map > fa_threshold, 1, 0)
    #seeding_mask in our case we can just use the same mask as the tracking_mask to seed in all the white matter
    seeding_mask = tracking_mask
    #step_size généralement 0.5mm since this is smaller than the resolution of our image that has a voxel size of 2 x 2 x 2.6 anisotropic we need interpolation
    #interpolation How is this done? I don't know

    #stopping_criteria is ensuring that streamlines are only generated in the tracking mask with this check tracking_mask[current_coordinate] == True
    #angular_constraint no direction changes of more than 45 degrees

    rng = np.random.default_rng()

    streamlines = [] 

    # Get all valid coordinates and ensure the seeding positions are unique
    coordinates = np.argwhere(seeding_mask)
    chosen = rng.choice(len(coordinates), size=number_of_seeds, replace=False)
    seeds = coordinates[chosen]

    # Choose current_coorinate initially from the seeding mask
    for coordinate in seeds:
        # Get a unique seed coordinate in the white matter mask
        # Pick a coordinate from the valid coordinates
        coordinate = coordinate.astype(float)
        idx = tuple(np.round(coordinate).astype(int))
        points_forward = [coordinate.copy()]
        points_backward = [coordinate.copy()]
        temp_coord = coordinate
        temp_idx = idx
        
        stop = False
        previous_direction = None

        #For a maximum number of steps
        for i in range(0, int(200/step_size)):
            direction_at_coordinate = principle_direction_data[idx]

            # Check the angular constraint against the previous step
            if previous_direction is not None:
                # Eigenvector sign is arbitrary: flip it if it points backwards
                if np.dot(direction_at_coordinate, previous_direction) < 0:
                    direction_at_coordinate = -direction_at_coordinate
                # dot of two unit vectors = cos(angle); smaller cos = sharper turn
                if np.dot(direction_at_coordinate, previous_direction) < np.cos(np.deg2rad(angular_constraint)):
                    stop = True
                    break
            previous_direction = direction_at_coordinate

            # Take the step
            coordinate = coordinate + (step_size * direction_at_coordinate) / voxel_size
            idx = tuple(np.round(coordinate).astype(int))
            if np.any(np.array(idx) < 0) or tracking_mask[idx] == False or stop == True:
                break
            points_forward.append(coordinate.copy())

        #Do this for the other direction as well seed principle direction but 180 degrees turn

        stop = False
        previous_direction = None
        coordinate = temp_coord
        idx = temp_idx

        #For a maximum number of steps in the other direction as well
        for i in range(0, int(200/step_size)):
            direction_at_coordinate = -principle_direction_data[idx]

            # Check the angular constraint against the previous step
            if previous_direction is not None:
                # Eigenvector sign is arbitrary: flip it if it points backwards
                if np.dot(direction_at_coordinate, previous_direction) < 0:
                    direction_at_coordinate = -direction_at_coordinate
                # dot of two unit vectors = cos(angle); smaller cos = sharper turn
                if np.dot(direction_at_coordinate, previous_direction) < np.cos(np.deg2rad(angular_constraint)):
                    stop = True
                    break
            previous_direction = direction_at_coordinate

            # Take the step
            coordinate = coordinate + (step_size * direction_at_coordinate) / voxel_size
            idx = tuple(np.round(coordinate).astype(int))
            if np.any(np.array(idx) < 0) or tracking_mask[idx] == False or stop == True:
                break
            points_backward.append(coordinate.copy())

        # Before saving the streamline filter the ones under 20mm i.e. streamlines with less than 20//step_size points
        # Ensure we don't add the 
        streamline = np.array(points_backward[::-1] + points_forward[1:])
        if len(streamline) > 20//step_size:
            streamlines.append(streamline)

    # Save tractogram
    sft = StatefulTractogram(streamlines, direction_image, Space.VOX)
    save_tractogram(sft, str(Path('../Results/tracking.tck')), bbox_valid_check=False)  
    return

#tensor_estimation()
#information_from_tensor()
#deterministic_tracking(100000,0.1, 0.5, 45)

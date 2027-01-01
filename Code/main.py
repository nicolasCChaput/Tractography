#main of TP3 for IMN708
#Thomas Alexandre and Nicolas Claveau-Chaput
#This main file calls the functions defined in the other files
#
#All Usage examples:
#   python main.py tensor_estimation
#   python main.py information_from_tensor
#   python main.py deterministic_tracking --number_of_seeds 100000 --fa_threshold 0.1 --step_size 0.5 --angular_constraint 45
#   python main.py fmri_preprocessing --fmri ../Data/fmri.nii.gz --ideal ../Data/ideal.txt --out_dir ../Results/fmri --fwhm 5 --outlier_frac 0.05
#   python main.py fmri_activation --fmri_dir ../Results/fmri --ideal ../Data/ideal.txt --q 0.001 --min_voxels 20 --max_regions 8
#   python main.py fmri_figures --fmri_dir ../Results/fmri --ideal ../Data/ideal.txt --names ../Results/fmri/region_names.txt
#   python main.py fusion --fmri_mean ../Results/fmri/fmri_mean.nii.gz --labels ../Results/fmri/activation_labels.nii.gz --fmri_mask ../Results/fmri/fmri_mask.nii.gz --dwi ../Data/dmri.nii.gz --t1 ../Data/t1.nii.gz --tractogram ../Results/tracking.tck --names ../Results/fmri/region_names.txt --out_dir ../Results/fusion

import argparse

def given(args, *names):
    """
    Returns only the arguments that were typed on the command line,
    so the function's own default values are used for the others
    """
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}

def main():
    """
    This is the main function of the project
    """
    parser = argparse.ArgumentParser(description="IMN708 TP3 - Fusion IRM de diffusion et fonctionnelle")

    parser.add_argument("function", choices=["tensor_estimation", "information_from_tensor","deterministic_tracking", "fmri_preprocessing", "fmri_activation", "fmri_figures", "fusion"], help="Function you want to run")
    parser.add_argument("--number_of_seeds", type=int, help="Number of seeds")
    parser.add_argument("--fa_threshold", type=float, help="FA threshold")
    parser.add_argument("--step_size", type=float, help="Step Size")
    parser.add_argument("--angular_constraint", type=float, help="Maximum deviation angle in tracking step in degrees")
    parser.add_argument("--fmri", help="Raw 4D fMRI image (required for fmri_preprocessing)")
    parser.add_argument("--ideal", help="Ideal time course of the task (required for fmri_preprocessing, fmri_activation and fmri_figures)")
    parser.add_argument("--out_dir", help="Output folder (required for fmri_preprocessing and fusion)")
    parser.add_argument("--fwhm", type=float, help="FWHM (mm) of the Gaussian smoothing kernel. Default: 5")
    parser.add_argument("--outlier_frac", type=float, help="Censor volumes having more than this fraction of outlier voxels. Default: 0.05")
    parser.add_argument("--fmri_dir", help="Output folder of fmri_preprocessing (required for fmri_activation and fmri_figures)")
    parser.add_argument("--q", type=float, help="False discovery rate of the Benjamini-Hochberg correction. Default: 0.001")
    parser.add_argument("--min_voxels", type=int, help="Clusters smaller than this are removed. Default: 20")
    parser.add_argument("--max_regions", type=int, help="Maximum number of activation areas kept. Default: 8")
    parser.add_argument("--names", help="Text file with the name of every activation area, one per line (optional for fmri_figures and fusion)")
    parser.add_argument("--fmri_mean", help="Mean fMRI volume from fmri_preprocessing (required for fusion)")
    parser.add_argument("--labels", help="Activation label map from fmri_activation (required for fusion)")
    parser.add_argument("--fmri_mask", help="fMRI brain mask, helps the fMRI to T1 registration (optional for fusion)")
    parser.add_argument("--dwi", help="4D diffusion image, first volume is the b0 (required for fusion)")
    parser.add_argument("--t1", help="Anatomical T1 image (required for fusion)")
    parser.add_argument("--tractogram", help="Tractogram from deterministic_tracking (required for fusion)")
    parser.add_argument("--dilation", type=int, help="Voxels added around each activation area before checking streamline endpoints (fusion). Default: 1")
    args = parser.parse_args()

    # Each function is imported only when it is called, so that the DTI dependencies
    # (dipy, ants, antspynet) are not needed to run the fMRI part, and vice versa
    if args.function == "tensor_estimation":
        from dti import tensor_estimation
        tensor_estimation()

    elif args.function == "information_from_tensor":
        from dti import information_from_tensor
        information_from_tensor()

    elif args.function == "deterministic_tracking":
        from dti import deterministic_tracking
        deterministic_tracking(**given(args, "number_of_seeds", "fa_threshold", "step_size", "angular_constraint"))

    elif args.function == "fmri_preprocessing":
        from fmri_preprocessing import fmri_preprocessing
        fmri_preprocessing(args.fmri, args.ideal, args.out_dir, **given(args, "fwhm", "outlier_frac"))

    elif args.function == "fmri_activation":
        from fmri_activation import fmri_activation
        fmri_activation(args.fmri_dir, args.ideal, **given(args, "q", "min_voxels", "max_regions"))
    elif args.function == "fmri_figures":
        missing = [name for name in ("fmri_dir", "ideal") if getattr(args, name) is None]
        if missing:
            parser.error("fmri_figures requires: " + ", ".join("--" + name for name in missing))
        from fmri_figures import fmri_figures
        fmri_figures(args.fmri_dir, args.ideal, args.names)

    elif args.function == "fusion":
        missing = [name for name in ("fmri_mean", "labels", "dwi", "t1", "tractogram", "out_dir") if getattr(args, name) is None]
        if missing:
            parser.error("fusion requires: " + ", ".join("--" + name for name in missing))
        from fusion_modalities import fusion, export_label_surfaces
        fusion(args.fmri_mean, args.dwi, args.t1, args.labels, args.tractogram, args.out_dir,
               args.fmri_mask, args.names, **given(args, "dilation"))
        export_label_surfaces('../Results/fusion/labels_in_dwi.nii.gz',
                      '../Results/fusion/surfaces',
                      '../Results/fmri/region_names.txt')

    return


if __name__ == "__main__":
    main()
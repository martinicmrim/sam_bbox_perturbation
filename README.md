# Experiments on SAM-like models
Experiments on perturbed bounding boxes with the Medical Segment Anything (SAM) models

## Publication

The results of our experiments has been published: *Melanoma Segmentation with SAM-Like Models: Assessing the Influence and Limits of Bounding Box Input*, Nicolas MARTIN, Philippe Mulhem, Jean-Pierre Chevallet presented at CBMI 2025 (Dublin, Ireland)

## Instruction
1. To run the experiments, use the provided Dockerfile, which includes all required dependencies.
2. Download the model weights for SAM and MedSAM:
   a. SAM: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth 
   b. MedSAM: https://drive.google.com/drive/folders/1ETWmi4AiniJeWOt6HAsYgTjYv_fkgzoN?usp=drive_link
3. Define the experiment parameters in SAM_experiments.py (e.g., type of perturbation, path to weights, etc.).

Experiments were performed on a system with an NVIDIA A6000 GPU (48 GB VRAM), Intel Xeon Silver 4208 CPU (16 cores), and 128 GB RAM.

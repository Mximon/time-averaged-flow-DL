ABSTRACT:
The emission of brake wear particles (BWP) is the subject of new regulatory measures due to the well-established adverse effects of micro-particles on human health. Understanding the airflow around the contact between the brake rotor and pad is critical to modelling how particles produced by the tribological interface are entrained, trapped, and transported toward sampling outlets. However, classical Computational Fluid Dynamics (CFD) simulations become prohibitively expensive when parametric sweeps across operating conditions are required. In this master’s thesis, two purely data-driven deep learning surrogates, a Tensorised Fourier Neural Operator (TFNO) and a modified UNet-3, are trained to predict the two-dimensional, time-averaged, isothermal, incompressible laminar flow around a surface-mounted rectangular obstacle, serving as a simplified representation of an experimental pin-on-disc tribometer. Using a sparse dataset of 94 OpenFOAM simulations generated via adaptive sampling across a Hopf bifurcation, both models reconstruct the velocity and pressure fields accurately within the training distribution, achieving mean relative L2 errors below 1% on the streamwise velocity component and enabling accurate estimation of drag, lift, and skin friction coefficients. UNet-3 achieves stronger pointwise field accuracy and benefits uniformly from a spatially weighted H1 loss, whereas FNO yields lower interpolation errors on integrated aerodynamic forces. Performance degrades sharply within the narrow transition window to periodic vortex shedding and during out-of-distribution extrapolation, particularly at low Reynolds numbers. Once trained, both surrogates reduce inference time to tens of milliseconds-delivering a computational speed-up of roughly 105× over transient CFD simulations on consumer-friendly hardware.

###########################

Datasets: contains the script to build and save the datasets in torch.Tensor of torch.float32 format

FNO: contains the architecture, training and evaluation scripts for the FNO

UNet3: contains the architecture, training and evaluation scripts for the UNet3

Plotter: contains scripts to run the unseen Reynolds sweep and plot C_d and recirculation length, plot side-by-side comparison of model
prediction and ground truth, plot the side-by-side comparison of the rel l2 on the id and ood test sets

OpenFOAM: contains the necessary to script to run OpenFOAM simulations in parallel on Google Colab

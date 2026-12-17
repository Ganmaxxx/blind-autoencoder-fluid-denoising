# Blind Denoising of Turbulent Flows

This repository compares a self-supervised convolutional autoencoder with channel attention against truncated Proper Orthogonal Decomposition (POD) for denoising two-dimensional turbulent jet fields without clean ground-truth targets during training.

## Overview

Experimental optical measurements (such as PLIF or PIV) are degraded by noise that obscures small scales and gets amplified by spatial differentiation. Standard supervised learning cannot be used here because noise-free references do not exist experimentally.

This work adapts the blind denoising approach of Gu et al. (2024) in two steps. First, the methods are benchmarked quantitatively on Large Eddy Simulation (LES) data of a turbulent jet (axial velocity component *u*) corrupted with additive white Gaussian noise across six levels ($1/\mathrm{SNR} \in \{0.03, 0.1, 0.8, 5, 20, 80\}$). The autoencoder is then applied directly to experimental PLIF measurements of an air jet at IRPHE, where no ground truth is available ($1/\mathrm{SNR} \approx 0.024$ after $8\times8$ binning).

## Methods

As a linear baseline, POD is computed via the Sirovich (1987) method of snapshots and truncated blindly using the Raiola et al. (2015) criterion ($\tau = 10^{-3}$).

The non-linear approach is a convolutional autoencoder with four downsampling and upsampling stages, $\tanh$ activations, Squeeze-and-Excitation channel attention at the outer 16-channel layers, and a bottleneck latent vector of size $n \in \{128, 256, 512\}$. It is trained with an $L^1$ reconstruction loss directly on the noisy inputs, using automatic early stopping based on the first derivative of the Savitzky-Golay smoothed loss to limit noise memorization.

Performance on the LES dataset is evaluated using three complementary metrics: the relative $L^2$ reconstruction error ($e_2$), the relative $L^2$ error on the spatial gradient magnitude ($e_\nabla$) computed with centered finite differences, and the 1D longitudinal power spectral density $E(k_x)$ averaged over time and a narrow radial band around the jet centerline.

## Results

### Global and gradient errors

![Global comparison](images/comparaison_globale_AE_POD.png)

Two distinct regimes emerge depending on the noise level and the latent space size. Under low to moderate noise ($1/\mathrm{SNR} \le 5$), the autoencoder outperforms POD on both global and gradient errors. For $1/\mathrm{SNR} \le 0.8$, a larger bottleneck ($n=512$) gives the best accuracy by capturing fine non-linear structures ($e_2 = 0.100$ to $0.123$ and $e_\nabla = 0.514$ to $0.539$, versus $e_2 = 0.114$ to $0.194$ and $e_\nabla = 0.544$ to $0.631$ for POD).

Under high noise ($1/\mathrm{SNR} > 5$), large latent spaces ($n=256$ and $512$) begin memorizing high-frequency fluctuations before early stopping triggers, which degrades both metrics and gets strongly amplified in the gradients. Reducing the bottleneck to $n=128$ acts as a structural regularizer: it remains competitive with POD up to $1/\mathrm{SNR} = 20$ in $L^2$ error and keeps lower gradient errors across the entire tested range ($e_\nabla = 0.840$ versus $1.844$ for POD at $1/\mathrm{SNR} = 80$).

### Qualitative comparison (LES, $1/\mathrm{SNR} = 0.1$)

![LES field comparison](images/comparison_LES_POD_AE.png)

At $1/\mathrm{SNR} = 0.1$, both methods remove the Gaussian noise and recover the main jet structures. The autoencoder ($n=512$) achieves lower errors ($e_2 = 0.104$, $e_\nabla = 0.520$) than POD ($r^*=53$, $e_2 = 0.143$, $e_\nabla = 0.595$) and produces slightly sharper shear-layer contours, at the cost of a light smoothing of the smallest scales.

### Spectral analysis

![Spectral analysis](images/spectral_analysis_report.png)

POD truncation loses energy across large and intermediate scales while retaining a high-frequency noise floor ($k_x \gtrsim 30$). The convolutional autoencoder suppresses this high-frequency plateau, with the latent dimension $n$ directly controlling the cutoff wavenumber before dissipative smoothing sets in.

### Application to experimental PLIF data

![PLIF comparison](images/comparison_PLIF_POD_AE.png)

On the experimental PLIF dataset ($1/\mathrm{SNR} \approx 0.024$), the autoencoder ($n=512$, stopped around epoch 1050) removes granular noise more cleanly across the field than POD ($r^*=223$), while slightly smoothing fine peripheral structures. Both methods preserve stationary optical artifacts (vignetting and laser-sheet inhomogeneities) because they remain identical across snapshots and are treated as part of the coherent signal without ground truth.

## Perspectives

Future work could replace the additive white Gaussian noise on the LES benchmark with more realistic models incorporating signal-dependent photon noise and spatially correlated defects. Dedicated radiometric preprocessing would also help isolate stationary optical artifacts before denoising. Finally, testing alternative POD truncation criteria such as Gavish and Donoho (2014) would help assess whether a less restrictive linear truncation improves the recovery of intermediate scales at low and moderate noise.

## References

Gu, F., Discetti, S., Liu, Y., Cao, Z., & Peng, D. (2024). *Denoising image-based experimental data without clean targets based on deep autoencoders.* Experimental Thermal and Fluid Science, 156:111195.

Raiola, M., Discetti, S., & Ianiro, A. (2015). *On PIV random error minimization with optimal POD-based low-order reconstruction.* Experiments in Fluids, 56.

Towne, A., et al. (2023). *A database for reduced-complexity modeling of fluid flows.* AIAA Journal, 61(7):2867–2892.

Raiola, M., & Kriegseis, J. (2026). *Hilbert proper orthogonal decomposition: A tool for educing advective wavepackets from flow field data.* Dataset and Processing Codes, v1.0.0.
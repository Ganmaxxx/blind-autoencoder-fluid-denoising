# Overview

This repository investigates the efficacy of self-supervised, attention-based autoencoders for the denoising of Large Eddy Simulation (LES) data, specifically under varying Signal-to-Noise Ratio (SNR) regimes (Work in progress). By benchmarking against Proper Orthogonal Decomposition (POD) — the linear standard in fluid mechanics — this work aims to quantify the non-linear reconstruction capabilities of deep learning architectures in recovering turbulent structures from degraded experimental measurements.

## Methodology

* **Dataset (Turbulent Jet LES):** The benchmark utilizes a high-fidelity Large Eddy Simulation (LES) dataset of a turbulent jet, extracted from the comprehensive study by Towne et al. (2023, AIAA J., DOI: 10.2514/1.J062203). This subset provides the ground-truth spatial fields and coherent structures required to rigorously validate the reconstruction algorithms.
* **Linear Projection (POD):** A truncation-based decomposition utilizing the Sirovich method of snapshots. The optimal truncation rank is determined via the Raiola et al. criterion.
* **Non-Linear Autoencoder:** A self-supervised architecture employing spatial attention to capture non-linear flow dependencies. To mitigate noise-overfitting, training is regulated by the Gu et al. (2024) early stopping criterion.

## Evaluation Metrics

To rigorously quantify the reconstruction fidelity of the flow fields, we employ three complementary metrics:

* **MSE (Mean Squared Error):** Quantifies the average squared difference between the ground truth and the reconstructed field. It serves as a fundamental indicator of the global energy deviation.
* **PSNR (Peak Signal-to-Noise Ratio):** Expressed in decibels (dB), it measures the ratio between the maximum signal power and the corruption noise, providing an objective comparison of signal restoration quality.
* **SSIM (Structural Similarity Index):** Models human visual perception to evaluate local structural patterns. It is our primary metric for verifying that turbulent structures, such as vortices and shear layers, remain morphologically consistent.

### Results
![AE Output](images/AE_output_512_EP900.png)

| Method / Vector Size | MSE (x10⁻⁴) | PSNR (dB) | SSIM |
| :--- | :---: | :---: | :---: |
| **AutoEncoder vec 128**  | 18.7445 | 27.50 | 0.8368 |
| **AutoEncoder vec 256**  | 13.4891 | 28.72 | 0.8631 |
| **AutoEncoder vec 512**  | 12.1407 | 29.18 | 0.8879 |
| **POD (155 modes)** | **9.2932** | **30.32** | **0.8871** |

## Quantitative Analysis

The quantitative results highlight a distinct trade-off between global energy fidelity and structural preservation. The linear POD (155 modes) yields the best global signal restoration, minimizing MSE (9.29x10⁻⁴) and maximizing PSNR (30.32 dB). Conversely, the Autoencoder's performance scales monotonically with its latent capacity. Notably, the AE configuration with a 512-dimensional latent space achieves a highly competitive PSNR while slightly outperforming POD in structural fidelity (SSIM: 0.8879 vs. 0.8871). This demonstrates that while POD excels at minimizing pixel-wise energy deviation, the attention-based non-linear autoencoder is highly effective at preserving the morphological integrity of complex turbulent structures.

## Spectral Analysis

![PSD](images/PSD.png)
The Power Spectral Density (PSD) analysis confirms that both reconstruction methods successfully preserve the turbulent energy cascade. At high spatial frequencies, the noisy input exhibits an artificial energy surplus induced by stochastic noise. Both the linear POD and the non-linear Autoencoder effectively suppress this noise floor while maintaining the physical spectral slope. The POD (155 modes) demonstrates slightly higher energy retention across intermediate scales, correlating with its superior PSNR. Nevertheless, the Autoencoder (latent vector: 512) exhibits robust high-frequency filtering capabilities, successfully capturing the underlying flow manifold without introducing non-physical spectral artifacts.

## Conclusion & Future Perspectives

At the current Signal-to-Noise Ratio (SNR), POD remains the optimal method. It achieves superior global energy reconstruction (PSNR/MSE) while being significantly less computationally intensive and easier to deploy than deep neural networks. However, the autoencoder's highly competitive structural fidelity (SSIM) highlights its strong potential for non-linear manifold learning. Moving forward, this study will expand to investigate harsher, low-SNR regimes — aligning with the framework of Gu et al. (2024). In these severely degraded conditions, the non-linear filtering capabilities of the attention-based autoencoder are expected to critically outperform the limitations of linear POD, fully justifying its computational cost.

## References

* **Gu, F., Discetti, S., Liu, Y., Cao, Z., & Peng, D. (2024).** *Denoising image-based experimental data without clean targets based on deep autoencoders*. Experimental Thermal and Fluid Science, 111195. [https://doi.org/10.1016/j.expthermflusci.2024.111195](https://doi.org/10.1016/j.expthermflusci.2024.111195)
* **Towne, A., et al. (2023).** *Lightwheel and wavepacket structures in a turbulent jet*. AIAA Journal, 61(7). [https://doi.org/10.2514/1.J062203](https://doi.org/10.2514/1.J062203)
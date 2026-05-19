# blind-autoencoder-fluid-denoising
PyTorch framework for fluid mechanics to denoise images without clean ground-truth targets. Based on Gu et al. (2024), this convolutional AE trains on raw noisy data. Features soft channel attention &amp; loss-derivative tracking for automated early stopping to extract turbulent fluctuations without overfitting noise.

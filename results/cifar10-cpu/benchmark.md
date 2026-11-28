| Noise | Intensity | Method | MSE ↓ | PSNR ↑ | SSIM ↑ | ms/image ↓ | Parameters |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| gaussian | 0.15 | Noisy Input | 0.01998 | 17.01 | 0.5367 | 0.003 | 0 |
| gaussian | 0.15 | Gaussian Filter | 0.00589 | 22.65 | 0.7435 | 0.180 | 0 |
| gaussian | 0.15 | Median Filter | 0.00691 | 21.71 | 0.6980 | 0.137 | 0 |
| gaussian | 0.15 | Bilateral Filter | 0.00891 | 20.53 | 0.6690 | 0.263 | 0 |
| gaussian | 0.15 | Non-Local Means | 0.01146 | 19.68 | 0.6572 | 11.050 | 0 |
| gaussian | 0.15 | Autoencoder | 0.00538 | 23.07 | 0.7702 | 3.628 | 42,115 |
| gaussian | 0.15 | U-Net | 0.00285 | 25.64 | 0.8586 | 9.036 | 467,875 |
| gaussian | 0.05 | Noisy Input | 0.00242 | 26.17 | 0.8522 | 0.003 | 0 |
| gaussian | 0.05 | Gaussian Filter | 0.00157 | 28.30 | 0.9117 | 0.160 | 0 |
| gaussian | 0.05 | Median Filter | 0.00286 | 25.94 | 0.8578 | 0.123 | 0 |
| gaussian | 0.05 | Bilateral Filter | 0.00110 | 29.76 | 0.9317 | 0.213 | 0 |
| gaussian | 0.05 | Non-Local Means | 0.00164 | 28.00 | 0.9091 | 10.042 | 0 |
| gaussian | 0.05 | Autoencoder | 0.00474 | 23.72 | 0.8000 | 3.065 | 42,115 |
| gaussian | 0.05 | U-Net | 0.00219 | 26.84 | 0.8833 | 7.790 | 467,875 |
| gaussian | 0.25 | Noisy Input | 0.04856 | 13.15 | 0.3555 | 0.003 | 0 |
| gaussian | 0.25 | Gaussian Filter | 0.00929 | 20.51 | 0.6439 | 0.171 | 0 |
| gaussian | 0.25 | Median Filter | 0.01174 | 19.52 | 0.5448 | 0.227 | 0 |
| gaussian | 0.25 | Bilateral Filter | 0.03456 | 14.64 | 0.4115 | 0.233 | 0 |
| gaussian | 0.25 | Non-Local Means | 0.04454 | 13.58 | 0.3770 | 10.207 | 0 |
| gaussian | 0.25 | Autoencoder | 0.00736 | 21.53 | 0.7028 | 3.577 | 42,115 |
| gaussian | 0.25 | U-Net | 0.00742 | 21.33 | 0.7076 | 8.258 | 467,875 |
| salt_pepper | 0.05 | Noisy Input | 0.01591 | 18.07 | 0.6413 | 0.003 | 0 |
| salt_pepper | 0.05 | Gaussian Filter | 0.00528 | 22.90 | 0.7761 | 0.172 | 0 |
| salt_pepper | 0.05 | Median Filter | 0.00252 | 26.85 | 0.8986 | 0.134 | 0 |
| salt_pepper | 0.05 | Bilateral Filter | 0.01604 | 18.03 | 0.6301 | 0.162 | 0 |
| salt_pepper | 0.05 | Non-Local Means | 0.01517 | 18.29 | 0.6431 | 12.223 | 0 |
| salt_pepper | 0.05 | Autoencoder | 0.00656 | 22.12 | 0.7271 | 3.470 | 42,115 |
| salt_pepper | 0.05 | U-Net | 0.00614 | 22.31 | 0.7572 | 8.603 | 467,875 |
| salt_pepper | 0.15 | Noisy Input | 0.04725 | 13.29 | 0.3790 | 0.003 | 0 |
| salt_pepper | 0.15 | Gaussian Filter | 0.00962 | 20.41 | 0.6454 | 0.165 | 0 |
| salt_pepper | 0.15 | Median Filter | 0.00394 | 24.70 | 0.8683 | 0.126 | 0 |
| salt_pepper | 0.15 | Bilateral Filter | 0.04686 | 13.33 | 0.3558 | 0.257 | 0 |
| salt_pepper | 0.15 | Non-Local Means | 0.04472 | 13.55 | 0.3803 | 10.488 | 0 |
| salt_pepper | 0.15 | Autoencoder | 0.01165 | 19.48 | 0.6024 | 3.457 | 42,115 |
| salt_pepper | 0.15 | U-Net | 0.01966 | 17.15 | 0.5355 | 7.830 | 467,875 |
| poisson | 0.1 | Noisy Input | 0.00442 | 23.66 | 0.7991 | 0.002 | 0 |
| poisson | 0.1 | Gaussian Filter | 0.00212 | 26.95 | 0.8834 | 0.137 | 0 |
| poisson | 0.1 | Median Filter | 0.00339 | 25.10 | 0.8327 | 0.098 | 0 |
| poisson | 0.1 | Bilateral Filter | 0.00156 | 28.22 | 0.9089 | 0.180 | 0 |
| poisson | 0.1 | Non-Local Means | 0.00267 | 25.83 | 0.8630 | 9.344 | 0 |
| poisson | 0.1 | Autoencoder | 0.00479 | 23.68 | 0.7976 | 2.873 | 42,115 |
| poisson | 0.1 | U-Net | 0.00223 | 26.76 | 0.8819 | 7.176 | 467,875 |
| poisson | 0.2 | Noisy Input | 0.01654 | 17.91 | 0.5947 | 0.002 | 0 |
| poisson | 0.2 | Gaussian Filter | 0.00546 | 22.75 | 0.7618 | 0.123 | 0 |
| poisson | 0.2 | Median Filter | 0.00639 | 22.13 | 0.7262 | 0.085 | 0 |
| poisson | 0.2 | Bilateral Filter | 0.00720 | 21.59 | 0.7294 | 0.161 | 0 |
| poisson | 0.2 | Non-Local Means | 0.00637 | 22.17 | 0.7667 | 7.989 | 0 |
| poisson | 0.2 | Autoencoder | 0.00530 | 23.17 | 0.7767 | 2.449 | 42,115 |
| poisson | 0.2 | U-Net | 0.00279 | 25.76 | 0.8639 | 6.494 | 467,875 |

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from normalising import create_frequency_mesh
from forward_problem import add_blur_noise, save_gray
from mu_grid import scan_mu_and_show

def generalised_reconstruction_filter(f_true, k_hat, omega2, method, mu, g_hat):
    # Define Penalty (on centered grid):
    if method == "L2":
        p_sq = np.ones(f_true.shape)
    elif method == "H1": # Squared Gradient Magnitude
        p_sq = omega2
    elif method == "H2": # Squared Laplacian Magnitude
        p_sq = omega2**2
    
    # Shift Penalty to match FFT:
    p_sq_hat = np.fft.ifftshift(p_sq)
    # Compute the filter
    denominator = np.abs(k_hat)**2 + mu * p_sq_hat
    f_mu_hat = (np.conj(k_hat) * g_hat) / denominator
    f_mu = np.real(np.fft.ifft2(f_mu_hat))

    return f_mu

if __name__ == "__main__":
    f_true = np.load("f_true_256.npy")
    k_hat, omega2 = create_frequency_mesh(N=256, M=256, sigma_blur=30)
    g_clean, g, g_hat_20 = add_blur_noise(f_true, k_hat, snr_db = 20)
    g_clean, g, g_hat_40 = add_blur_noise(f_true, k_hat, snr_db = 40)

    outdir = Path("report_images")
    outdir.mkdir(exist_ok=True)

    l2_reconstruction_20 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "L2", mu = 3e-2, g_hat = g_hat_20) 
    h1_reconstruction_20 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "H1", mu = 3e-5, g_hat = g_hat_20)
    h2_reconstruction_20 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "H2", mu = 1e-7, g_hat = g_hat_20)

    l2_reconstruction_40 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "L2", mu = 1e-2, g_hat = g_hat_40)
    h1_reconstruction_40 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "H1", mu = 1e-6, g_hat = g_hat_40)
    h2_reconstruction_40 = generalised_reconstruction_filter(f_true, k_hat, omega2, method = "H2", mu = 1e-9, g_hat = g_hat_40)

    save_gray(l2_reconstruction_20, outdir / "l2_reconstruction_20.png", clip01=True)
    save_gray(h1_reconstruction_20, outdir / "h1_reconstruction_20.png", clip01=True)
    save_gray(h2_reconstruction_20, outdir / "h2_reconstruction_20.png", clip01=True)

    save_gray(l2_reconstruction_40, outdir / "l2_reconstruction_40.png", clip01=True)
    save_gray(h1_reconstruction_40, outdir / "h1_reconstruction_40.png", clip01=True)
    save_gray(h2_reconstruction_40, outdir / "h2_reconstruction_40.png", clip01=True)


    def save_cropped_reconstruction(image, path, crop_coords):
        r0, r1, c0, c1 = crop_coords
        # Extract the region of interest
        cropped_img = image[r0:r1, c0:c1]
        plt.imsave(path, cropped_img, cmap='gray')

    crop = (80, 140, 80, 140)
    save_cropped_reconstruction(l2_reconstruction_20, outdir / "l2_crop_20.png", crop)
    save_cropped_reconstruction(h1_reconstruction_20, outdir / "h1_crop_20.png", crop)
    save_cropped_reconstruction(h2_reconstruction_20, outdir / "h2_crop_20.png", crop)

    # To chose the optimal mu for each penalty/noise I use a grid to compare results with different mu values:
    mus10 = np.logspace(-10, 0, 15)
    mu_L2 = scan_mu_and_show(g_hat_40, f_true, k_hat, omega2, "L2", mus=mus10, crop=crop)
    mu_H1 = scan_mu_and_show(g_hat_40, f_true, k_hat, omega2, "H1", mus=mus10, crop=crop)
    mu_H2 = scan_mu_and_show(g_hat_40, f_true, k_hat, omega2, "H2", mus=mus10, crop=crop)
    print("Chosen mus (coarse):", {"L2": mu_L2, "H1": mu_H1, "H2": mu_H2})

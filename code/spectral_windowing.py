import numpy as np
from normalising import create_frequency_mesh
from forward_problem import save_gray, add_blur_noise
from pathlib import Path

def spectral_windowing (k_hat, g_hat, omega2, Omega):
    # Centered window
    omega_centered = np.sqrt(omega2)
    W_centered = (omega_centered < Omega).astype(float)  # 0/1 mask

    # Shift window layout to match fft2 outputs
    W = np.fft.ifftshift(W_centered)

    # Truncated inverse (ensure not diving by zero)
    f_hat = np.zeros_like(g_hat, dtype=np.complex128)
    mask = (W == 1) & (np.abs(k_hat) > 1e-12)
    f_hat[mask] = g_hat[mask] / k_hat[mask]

    # Back to spatial domain
    f_reconstructed = np.real(np.fft.ifft2(f_hat))
    return f_reconstructed

if __name__ == "__main__":
    f_true = np.load("f_true_256.npy")
    k_hat, omega2 = create_frequency_mesh(N=256, M=256, sigma_blur=30)
    g_clean, g, g_hat_20 = add_blur_noise(f_true, k_hat, snr_db = 20)
    g_clean, g, g_hat_40 = add_blur_noise(f_true, k_hat, snr_db = 40)

    outdir = Path("report_images")
    outdir.mkdir(exist_ok=True)
    
    save_gray(spectral_windowing(k_hat, g_hat_20, omega2, Omega=25), outdir / "windowing_reconstruction_25_20.png", clip01=True)
    save_gray(spectral_windowing(k_hat, g_hat_20, omega2, Omega=45), outdir / "windowing_reconstruction_45_20.png", clip01=True)
    save_gray(spectral_windowing(k_hat, g_hat_20, omega2, Omega=90), outdir / "windowing_reconstruction_90_20.png", clip01=True)

    save_gray(spectral_windowing(k_hat, g_hat_40, omega2, Omega=25), outdir / "windowing_reconstruction_25_40.png", clip01=True)
    save_gray(spectral_windowing(k_hat, g_hat_40, omega2, Omega=45), outdir / "windowing_reconstruction_45_40.png", clip01=True)
    save_gray(spectral_windowing(k_hat, g_hat_40, omega2, Omega=90), outdir / "windowing_reconstruction_90_40.png", clip01=True)
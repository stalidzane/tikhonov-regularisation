import numpy as np
from numpy import fft
from PIL import Image
import matplotlib.pyplot as plt
from normalising import create_frequency_mesh
from pathlib import Path

def add_blur_noise(f_true, k_hat, snr_db):
    # Blurring the image:
    # Applying Fourier transform to get the image in the frequency domain
    f_hat = fft.fft2(f_true)
    # Applying blur kernel (convolution is multiplication in frequency domain)
    g_hat_clean = f_hat * k_hat
    # Going back to the spatial domain of the image
    g_clean = np.real(fft.ifft2(g_hat_clean))

    # Add Noise:  
    # Calculate noise standard deviation depending on SNR_dB
    sigma_noise = 10**(-snr_db / 20) * np.std(g_clean)
    # Generate random Gaussian noise centered in 0 with the previously calculated standard deviation
    noise = np.random.normal(0, sigma_noise, g_clean.shape)
    # Add noise to the image
    g = g_clean + noise
    # Create the frequency spectrum of noisy image
    g_hat = fft.fft2(g)

    def plot_noise():
        diff = g - g_clean
        plt.figure()
        plt.imshow(diff, cmap="gray")
        plt.colorbar()
        plt.title(f"Noise realization: g - g_clean ({snr_db} dB)")
        plt.axis("off")
        plt.show()

    # plot_noise()

    return g_clean, g, g_hat


def save_gray(img2d, path, clip01=True):
    """
    Save a 2D real image as an 8-bit grayscale PNG.
    If clip01=True: assumes intended range is [0,1] and clips to it.
    If clip01=False: rescales min..max to 0..1 for visualization only.
    """
    arr = np.asarray(img2d)
    if np.iscomplexobj(arr):
        arr = np.real(arr)

    if clip01:
        arr = np.clip(arr, 0, 1)
    else:
        mn, mx = float(arr.min()), float(arr.max())
        if mx > mn:
            arr = (arr - mn) / (mx - mn)
        else:
            arr = np.zeros_like(arr)

    out = (arr * 255).astype(np.uint8)
    Image.fromarray(out, mode="L").save(path)


def save_spectrum(img2d, path, eps=1e-12):
    """
    Save log-magnitude FFT spectrum (centered) as an 8-bit grayscale PNG.
    """
    arr = np.asarray(img2d)
    if np.iscomplexobj(arr):
        arr = np.real(arr)

    F = np.fft.fft2(arr)
    F_shift = np.fft.fftshift(F)

    mag = np.abs(F_shift)
    spec = np.log(mag + eps)  # log for visibility

    # Normalize to 0..1 for visualization
    spec -= spec.min()
    if spec.max() > 0:
        spec /= spec.max()

    out = (spec * 255).astype(np.uint8)
    Image.fromarray(out, mode="L").save(path)


if __name__ == "__main__":
    k_gaussian, _ = create_frequency_mesh()
    f_true = np.load("f_true_256.npy")

    g_clean, g_20, _ = add_blur_noise(f_true, k_gaussian, 20)
    g_clean, g_40, _ = add_blur_noise(f_true, k_gaussian, 40)

    outdir = Path("report_images")
    outdir.mkdir(exist_ok=True)

    # Ground truth
    save_spectrum(f_true, outdir / "01_f_true_spectrum.png")

    # Blurred (noise-free)
    save_gray(g_clean, outdir / "02_g_blurred.png", clip01=True)
    save_spectrum(g_clean, outdir / "02_g_blurred_spectrum.png")

    # Blurred + noisy 20db SNR
    save_gray(g_20, outdir / "03_g_noisy_20db.png", clip01=True)
    save_spectrum(g_20, outdir / "03_g_noisy_spectrum_20db.png")

    # Blurred + noisy 40db SNR
    save_gray(g_40, outdir / "04_g_noisy_40db.png", clip01=True)
    save_spectrum(g_40, outdir / "04_g_noisy_spectrum_40db.png")

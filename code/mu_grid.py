import numpy as np
import matplotlib.pyplot as plt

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

def scan_mu_and_show(g_hat, f_true, k_hat, omega2, method: str, mus, crop=None):
    """
    Coarse scan over 10 mus, show reconstructions in a grid, and print a simple metric (MSE).
    crop: None or (r0, r1, c0, c1) to zoom on an interesting region.
    """
    # Prepare figure layout
    n = len(mus)
    cols = 5
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(3.2 * cols, 3.2 * rows))

    best_mse = np.inf
    best_mu = None

    for i, mu in enumerate(mus):
        f_mu = generalised_reconstruction_filter(f_true, k_hat, omega2, method, mu, g_hat)
        # f_mu = tikhonov_recon(g, k_hat, P2, mu)
        mse = float(np.mean((f_mu - f_true)**2))
        if mse < best_mse:
            best_mse, best_mu = mse, mu

        # Crop for zoom if requested
        show_img = f_mu
        if crop is not None:
            r0, r1, c0, c1 = crop
            show_img = f_mu[r0:r1, c0:c1]

        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(show_img, cmap="gray")
        ax.set_title(f"{method}, mu={mu:.0e}\nMSE={mse:.2e}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    print(f"[{method}] best (by MSE over this coarse grid): mu = {best_mu:.0e}, MSE = {best_mse:.3e}")
    return best_mu
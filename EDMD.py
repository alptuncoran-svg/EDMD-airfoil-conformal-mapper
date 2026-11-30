import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# 1. CONSTRAINED COMPLEX LEAST-SQUARES SOLVER (KKT SYSTEM)
# =============================================================================

def constrained_complex_lstsq(Y, A, C_real=None, C_imag=None, r=None, reg_weights=None):
    """
    Solves min_{x in C^p} ||x @ A - Y||_2^2 + sum_j reg_weights[j] |x_j|^2
    subject to real-linear constraints:
        Re(x) @ C_real + Im(x) @ C_imag = r
    """
    p, N = A.shape
    A_r, A_i = A.real, A.imag
    Y_r, Y_i = Y.real, Y.imag

    A_tilde = np.block([
        [A_r,  A_i],
        [-A_i, A_r],
    ])  # (2p, 2N)
    Y_tilde = np.concatenate([Y_r, Y_i])  # (2N,)

    G = A_tilde @ A_tilde.T
    if reg_weights is not None:
        G = G + np.diag(np.concatenate([reg_weights, reg_weights]))
    rhs = A_tilde @ Y_tilde

    if C_real is None or C_real.shape[1] == 0:
        sol = np.linalg.lstsq(G, rhs, rcond=None)[0]
        return sol[:p] + 1j * sol[p : 2 * p]

    C_tilde = np.vstack([C_real, C_imag])  # (2p, k)
    k = C_tilde.shape[1]

    KKT = np.block([
        [G,         C_tilde],
        [C_tilde.T, np.zeros((k, k))],
    ])
    kkt_rhs = np.concatenate([rhs, r])
    sol = np.linalg.solve(KKT, kkt_rhs)
    return sol[:p] + 1j * sol[p : 2 * p]


# =============================================================================
# 2. AIRFOIL GEOMETRY & CONFORMAL BOUNDARY CORRESPONDENCE
# =============================================================================

def inverse_karman_trefftz_near_circle(w, w_te, w_le, te_angle=0.0, delta=0.008):
    """
    Maps an airfoil with trailing-edge wedge angle te_angle onto a smooth
    near-unit circle |zeta_kt| ~ 1 via the inverse Karman-Trefftz transform.
    """
    n = 2.0 - te_angle / np.pi
    w_1 = w_te
    w_2 = w_le + delta * (w_te - w_le)

    ratio = (w - w_1) / (w - w_2)
    mag = np.abs(ratio) ** (1.0 / n)

    # Unwrap phase starting at pi - te_angle/2 so upper/lower TE map to +/- pi/2
    ang = np.unwrap(np.angle(ratio))
    ang += np.round(((np.pi - 0.5 * te_angle) - ang[0]) / (2.0 * np.pi)) * (2.0 * np.pi)

    eta = mag * np.exp(1j * ang / n)
    return (1.0 + eta) / (1.0 - eta)


def generate_joukowsky_airfoil(N=256, zeta_0=-0.08 + 0.08j):
    """
    Generates an analytical Joukowsky airfoil in the unrotated circle plane
    where b_1 = R > 0 (Im(b_1) = 0) and trailing edge sits at z_te = exp(i * beta).
    """
    R = np.abs(1.0 - zeta_0)
    beta = np.angle(1.0 - zeta_0)
    theta_te = beta
    z_te = np.exp(1j * theta_te)

    theta = theta_te + 2.0 * np.pi * (np.arange(N) + 0.5) / N
    z = np.exp(1j * theta)

    zeta = zeta_0 + R * z
    w = zeta + 1.0 / zeta
    w_te = 2.0 + 0.0j
    w_le = np.min(w.real) + 1j * w.imag[np.argmin(w.real)]

    params = {
        "zeta_0": zeta_0,
        "R": R,
        "beta": beta,
        "z_te": z_te,
        "w_te": w_te,
        "w_le": w_le,
        "te_angle": 0.0,
        "zeta": zeta,
    }
    return z, w, params


def generate_naca4_airfoil(N=512, code="2412", n_dense=8192):
    """
    Generates a NACA 4-digit airfoil and solves for the conformal boundary
    correspondence w(z) with Im(b_1) = 0 via Karman-Trefftz + FFT Hilbert iteration.
    """
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t_max = int(code[2:]) / 100.0

    # Trailing-edge wedge angle tau = 2 * arctan(-dy_t/dx at x = 1)
    te_angle = 2.0 * np.arctan(1.21125 * t_max)

    s = np.linspace(0.0, 2.0 * np.pi, n_dense, endpoint=False)
    x = 0.5 * (1.0 + np.cos(s))

    yt = 5.0 * t_max * (
        0.2969 * np.sqrt(np.clip(x, 0.0, 1.0))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if m > 0.0 and p > 0.0:
        front = x < p
        back = ~front
        yc[front] = (m / p**2) * (2.0 * p * x[front] - x[front]**2)
        dyc_dx[front] = (2.0 * m / p**2) * (p - x[front])
        yc[back] = (m / (1.0 - p)**2) * ((1.0 - 2.0 * p) + 2.0 * p * x[back] - x[back]**2)
        dyc_dx[back] = (2.0 * m / (1.0 - p)**2) * (p - x[back])

    angle = np.arctan(dyc_dx)
    upper = s <= np.pi

    xu = x[upper] - yt[upper] * np.sin(angle[upper])
    yu = yc[upper] + yt[upper] * np.cos(angle[upper])
    xl = x[~upper] + yt[~upper] * np.sin(angle[~upper])
    yl = yc[~upper] - yt[~upper] * np.cos(angle[~upper])

    w_dense = np.concatenate([xu + 1j * yu, xl + 1j * yl])

    w_te = 1.0 + 0.0j
    w_le = 0.0 + 0.0j
    zeta_dense = inverse_karman_trefftz_near_circle(
        w_dense, w_te, w_le, te_angle=te_angle, delta=0.008
    )

    psi_dense = np.log(np.abs(zeta_dense))
    phi_dense = np.unwrap(np.angle(zeta_dense))
    phi_dense = phi_dense - phi_dense[0]
    phi_ext = np.append(phi_dense, 2.0 * np.pi)
    psi_ext = np.append(psi_dense, psi_dense[0])
    w_ext = np.append(w_dense, w_dense[0])

    # Theodorsen / Hilbert conjugate iteration
    theta_grid = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    v = np.zeros_like(theta_grid)
    for _ in range(50):
        phi_target = np.mod(theta_grid + v, 2.0 * np.pi)
        u = np.interp(phi_target, phi_ext, psi_ext)
        U = np.fft.fft(u)
        V = np.zeros_like(U)
        V[1 : N // 2] = 1j * U[1 : N // 2]
        V[N // 2 + 1 :] = -1j * U[N // 2 + 1 :]
        v = np.real(np.fft.ifft(V))

    # Solve exact root theta_te + v(theta_te) = 0 so phi(theta_te) = 0 (trailing edge)
    theta_ext = np.append(theta_grid, 2.0 * np.pi)
    v_ext = np.append(v, v[0])
    theta_te = -v[0]
    for _ in range(10):
        theta_te = -np.interp(np.mod(theta_te, 2.0 * np.pi), theta_ext, v_ext)
    z_te = np.exp(1j * theta_te)

    theta_half = theta_te + 2.0 * np.pi * (np.arange(N) + 0.5) / N
    v_half = np.interp(np.mod(theta_half, 2.0 * np.pi), theta_ext, v_ext)
    phi_final = np.mod(theta_half + v_half, 2.0 * np.pi)

    w = np.interp(phi_final, phi_ext, w_ext.real) + 1j * np.interp(phi_final, phi_ext, w_ext.imag)
    z = np.exp(1j * theta_half)

    params = {"z_te": z_te, "w_te": w_te, "w_le": w_le, "te_angle": te_angle}
    return z, w, params


# =============================================================================
# 3. EDMD OUTER-LAURENT OPERATOR WITH LIGHTHILL CONSTRAINTS
# =============================================================================

def build_lifted_matrices(z, w_scaled, zeta_nc, M):
    """
    Builds (M + 2) x N outer-Laurent observable matrices:
      Z = [z, 1, z^-1, ..., z^-M]^T
      W = [w_scaled, 1, zeta_nc^-1, ..., zeta_nc^-M]^T
    """
    exponents = np.arange(1, -M - 1, -1)[:, None]
    Z = z[None, :] ** exponents

    neg_exponents = np.arange(-1, -M - 1, -1)[:, None]
    W = np.vstack([
        w_scaled[None, :],
        np.ones((1, len(z)), dtype=complex),
        zeta_nc[None, :] ** neg_exponents,
    ])
    return Z, W


def edmd_conformal_airfoil_lighthill(
    z, w, z_te, w_te, w_le, te_angle=0.0, M=64, U_inf=1.0, alpha_deg=5.0
):
    """
    Computes the EDMD outer-Laurent operator K = W Z^+ and potential flow
    over the airfoil directly from K while enforcing Lighthill's constraints:
      1. Zero rotation at infinity: Im(b_1) = 0 and Im(d_0) = 0
      2. Contour closure / zero z^-1 residue: d_{-1} = 0
      3. Exact trailing-edge pin: w(z_te) = w_te
    """
    b1_est = np.mean(w / z)
    b0_est = np.mean(w)
    s0 = np.abs(b1_est)
    c0 = -b0_est

    w_scaled = (w + c0) / s0
    w_te_scaled = (w_te + c0) / s0

    zeta_nc = inverse_karman_trefftz_near_circle(
        w, w_te, w_le, te_angle=te_angle, delta=0.008
    )
    Z, W = build_lifted_matrices(z, w_scaled, zeta_nc, M)

    Z_pinv = np.linalg.pinv(Z)
    K = W @ Z_pinv

    # Enforce Lighthill zero-rotation & trailing-edge pin on K[0, :]
    p_map = M + 2
    exponents = np.arange(1, -M - 1, -1)
    te_basis = z_te ** exponents

    # Pin dw/dz(z_te) = 0 only for zero-angle cusps; for finite wedges let
    # spectral smoothing keep the corner clean without looping
    if te_angle < 1e-6:
        te_deriv_basis = exponents * (z_te ** (exponents - 1))
        C_map_r = np.zeros((p_map, 5))
        C_map_i = np.zeros((p_map, 5))
        r_map = np.zeros(5)

        C_map_i[0, 0] = 1.0
        C_map_r[:, 1] = te_basis.real
        C_map_i[:, 1] = -te_basis.imag
        r_map[1] = w_te_scaled.real
        C_map_r[:, 2] = te_basis.imag
        C_map_i[:, 2] = te_basis.real
        r_map[2] = w_te_scaled.imag
        C_map_r[:, 3] = te_deriv_basis.real
        C_map_i[:, 3] = -te_deriv_basis.imag
        C_map_r[:, 4] = te_deriv_basis.imag
        C_map_i[:, 4] = te_deriv_basis.real
        reg_map = None
    else:
        C_map_r = np.zeros((p_map, 3))
        C_map_i = np.zeros((p_map, 3))
        r_map = np.zeros(3)

        C_map_i[0, 0] = 1.0
        C_map_r[:, 1] = te_basis.real
        C_map_i[:, 1] = -te_basis.imag
        r_map[1] = w_te_scaled.real
        C_map_r[:, 2] = te_basis.imag
        C_map_i[:, 2] = te_basis.real
        r_map[2] = w_te_scaled.imag

        reg_map = np.zeros(p_map)
        reg_map[2:] = 1e-6 * (np.arange(1, M + 1) ** 4)

    K[0, :] = constrained_complex_lstsq(
        W[0, :], Z, C_map_r, C_map_i, r_map, reg_weights=reg_map
    )

    # Reconstruct airfoil coordinates directly from K
    w_reconstructed = (K[0, :] @ Z) * s0 - c0

    # Physical Laurent coefficients [b_1, b_0, b_-1, ..., b_-M]
    b = K[0, :] * s0
    b[1] -= c0
    b1 = b[0].real

    # Term-by-term differentiation for dw/dz
    deriv_coeffs = b * exponents
    deriv_powers = (exponents - 1)[:, None]
    dw_dz = deriv_coeffs @ (z[None, :] ** deriv_powers)

    # Solve circle flow (freestream in z-plane scales by conformal radius b1)
    theta_te = np.angle(z_te)
    alpha = np.deg2rad(alpha_deg)
    Gamma = 4.0 * np.pi * U_inf * b1 * np.sin(alpha - theta_te)

    Z_ext = Z[1:, :]  # Exterior basis [1, z^-1, ..., z^-M]^T
    p_ext = M + 1

    # Exact trailing-edge wedge factor (1 - z_te / z)^(1 - tau / pi)
    te_exp = 1.0 - te_angle / np.pi
    te_factor = (1.0 - z_te / z) ** te_exp
    inv_dw_dz_reg = te_factor / dw_dz

    # Lighthill constraints on q(z) = (1 - z_te/z)^te_exp * (dz/dw)_ext:
    #   Im(q_0) = 0  and  d_{-1} = q_{-1} + te_exp * z_te * q_0 = 0
    C_ext_r = np.zeros((p_ext, 3))
    C_ext_i = np.zeros((p_ext, 3))
    r_ext = np.zeros(3)

    C_ext_i[0, 0] = 1.0  # Im(q_0) = 0

    C_ext_r[0, 1] = te_exp * z_te.real
    C_ext_i[0, 1] = -te_exp * z_te.imag
    C_ext_r[1, 1] = 1.0

    C_ext_r[0, 2] = te_exp * z_te.imag
    C_ext_i[0, 2] = te_exp * z_te.real
    C_ext_i[1, 2] = 1.0

    reg_ext = None
    if te_angle > 1e-6:
        reg_ext = np.zeros(p_ext)
        reg_ext[2:] = 2e-5 * (np.arange(2, M + 1) ** 4)

    q_coeffs = constrained_complex_lstsq(
        inv_dw_dz_reg, Z_ext, C_ext_r, C_ext_i, r_ext, reg_weights=reg_ext
    )
    inv_dw_dz_reg_ext = q_coeffs @ Z_ext

    # Combine with regularized circle flow and wedge stagnation factor
    dW_dz_reg = U_inf * b1 * (np.exp(-1j * alpha) + (np.exp(1j * alpha) / z_te) / z)
    te_rem = (1.0 - z_te / z) ** (te_angle / np.pi)
    dW_dw = dW_dz_reg * inv_dw_dz_reg_ext * te_rem
    dz_dw_ext = inv_dw_dz_reg_ext / te_factor

    Cp = 1.0 - (np.abs(dW_dw) ** 2) / (U_inf**2)
    chord = np.max(w.real) - np.min(w.real)
    Cl = (2.0 * Gamma) / (U_inf * chord)

    d_minus_1 = q_coeffs[1] + te_exp * z_te * q_coeffs[0]
    diagnostics = {
        "b1": b[0],
        "d0": q_coeffs[0],
        "d_minus_1": d_minus_1,
        "rot_b1_rad": np.angle(b[0]),
        "rot_d0_rad": np.angle(q_coeffs[0]),
    }

    return {
        "K": K,
        "Z": Z,
        "W": W,
        "Z_pinv": Z_pinv,
        "w_reconstructed": w_reconstructed,
        "dw_dz": dw_dz,
        "dz_dw_ext": dz_dw_ext,
        "dW_dw": dW_dw,
        "Cp": Cp,
        "Cl": Cl,
        "chord": chord,
        "diagnostics": diagnostics,
    }


# =============================================================================
# 4. ANALYTICAL BENCHMARK & VISUALIZATION
# =============================================================================

def exact_joukowsky_cp(z, params, U_inf=1.0, alpha_deg=5.0):
    """Exact analytical Cp on a Joukowsky airfoil for validation."""
    alpha = np.deg2rad(alpha_deg)
    R, z_te, zeta = params["R"], params["z_te"], params["zeta"]

    dw_dz_reg = (R**2 * z * (zeta + 1.0)) / (zeta**2)
    dW_dz_reg = U_inf * R * (np.exp(-1j * alpha) + (np.exp(1j * alpha) / z_te) / z)
    dW_dw_exact = dW_dz_reg / dw_dz_reg
    return 1.0 - (np.abs(dW_dw_exact) ** 2) / (U_inf**2)


if __name__ == "__main__":
    alpha_deg = 5.0

    # --- Case A: Joukowsky Airfoil ---
    z_j, w_j, j_params = generate_joukowsky_airfoil(N=256, zeta_0=-0.08 + 0.08j)
    res_j = edmd_conformal_airfoil_lighthill(
        z_j, w_j,
        z_te=j_params["z_te"], w_te=j_params["w_te"], w_le=j_params["w_le"],
        te_angle=j_params["te_angle"], M=48, U_inf=1.0, alpha_deg=alpha_deg
    )
    cp_exact = exact_joukowsky_cp(z_j, j_params, U_inf=1.0, alpha_deg=alpha_deg)

    diag_j = res_j["diagnostics"]
    print("=== Joukowsky Airfoil (Lighthill-Constrained) ===")
    print(f"Max geometry error          : {np.max(np.abs(w_j - res_j['w_reconstructed'])):.3e}")
    print(f"Max Cp error vs exact       : {np.max(np.abs(cp_exact - res_j['Cp'])):.3e}")
    print(f"Lift coefficient Cl         : {res_j['Cl']:.4f}")
    print(f"Lighthill |d_-1| (closure)  : {np.abs(diag_j['d_minus_1']):.3e}")
    print(f"Lighthill arg(b_1) [rad]    : {diag_j['rot_b1_rad']:.3e}\n")

    # --- Case B: NACA 2412 Airfoil ---
    z_naca, w_naca, naca_params = generate_naca4_airfoil(N=512, code="2412")
    res_naca = edmd_conformal_airfoil_lighthill(
        z_naca, w_naca,
        z_te=naca_params["z_te"], w_te=naca_params["w_te"], w_le=naca_params["w_le"],
        te_angle=naca_params["te_angle"], M=64, U_inf=1.0, alpha_deg=alpha_deg
    )

    diag_n = res_naca["diagnostics"]
    print("=== NACA 2412 Airfoil (Lighthill-Constrained) ===")
    print(f"Max geometry error          : {np.max(np.abs(w_naca - res_naca['w_reconstructed'])):.3e}")
    print(f"Lift coefficient Cl         : {res_naca['Cl']:.4f}")
    print(f"Lighthill |d_-1| (closure)  : {np.abs(diag_n['d_minus_1']):.3e}")
    print(f"Lighthill arg(b_1) [rad]    : {diag_n['rot_b1_rad']:.3e}")

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. NACA 2412 Airfoil Geometry
    w_closed = np.append(w_naca, w_naca[0])
    w_rec_closed = np.append(res_naca["w_reconstructed"], res_naca["w_reconstructed"][0])
    axes[0].plot(w_closed.real, w_closed.imag, "k-", lw=2, label="Target NACA 2412")
    axes[0].plot(w_rec_closed.real, w_rec_closed.imag, "r--", lw=1.5, label="EDMD Reconstructed")
    axes[0].set_title("NACA 2412 Airfoil Geometry")
    axes[0].set_xlabel("x / c")
    axes[0].set_ylabel("y / c")
    axes[0].set_aspect("equal")
    axes[0].set_ylim(-0.25, 0.25)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. Joukowsky Cp vs Exact Analytical Theory
    xc_j = (w_j.real - np.min(w_j.real)) / res_j["chord"]
    axes[1].plot(xc_j, cp_exact, "k-", lw=2, label="Exact Analytical")
    axes[1].plot(xc_j[::4], res_j["Cp"][::4], "ro", ms=4, label="EDMD + Lighthill")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("x / c")
    axes[1].set_ylabel(r"$C_p$")
    axes[1].set_title(rf"Joukowsky $C_p$ ($\alpha = {alpha_deg}^\circ$)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. NACA 2412 Cp
    xc_naca = (w_naca.real - np.min(w_naca.real)) / res_naca["chord"]
    axes[2].plot(xc_naca, res_naca["Cp"], "b-", lw=1.8, label="EDMD + Lighthill")
    axes[2].invert_yaxis()
    axes[2].set_xlabel("x / c")
    axes[2].set_ylabel(r"$C_p$")
    axes[2].set_title(rf"NACA 2412 $C_p$ ($\alpha = {alpha_deg}^\circ$)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.show()
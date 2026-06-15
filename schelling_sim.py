"""
Statistical physics of the Schelling model of segregation
=========================================================
Original simulation code written to reconstruct and *extend* the results of

    L. Dall'Asta, C. Castellano and M. Marsili,
    "Statistical physics of the Schelling model of segregation",
    J. Phys. A: Math. Theor. 41, 224012 (2008); arXiv:0707.1681.

for the poster of the course *Physics of Economic and Social Systems*
(MSc Physics of Complex Systems and Biophysics).

The script produces five figures, all saved as PDF inside "Poster sample/":

  fig_static_1d.pdf   - constrained 1d model: u_inf(rho0) from a transfer-matrix
                        calculation (exact, equal a-priori weight) compared with
                        the frozen states selected by the constrained dynamics.
                        Reconstructs Fig. 1a of the paper.
  fig_scaling_1d.pdf  - unconstrained 1d model: data collapse of the interface
                        density n(t) ~ rho0 * psi(rho0 t^{1/2}). Reconstructs the
                        scaling result of Fig. 2, with the diffusion-limited
                        annihilation exponents delta=1, Delta=2, z=2.
  fig_snapshots_2d.pdf- unconstrained 2d model: snapshots of the coarsening
                        dynamics (segregation) at increasing times for f*=1/2.
  fig_coarsening_2d.pdf - unconstrained 2d model: growth of the characteristic
                        domain length L(t) ~ t^{1/2} (z=2) below void
                        percolation, and its arrest above it.
  fig_phase_2d.pdf    - ORIGINAL EXTENSION: phase diagram of the 2d model in the
                        (rho0, f*) plane, using the final segregation order
                        parameter. Locates the ordered (segregated) region and
                        the two disordered regions (too tolerant / too
                        intolerant), and the void-percolation boundary.

All randomness is seeded for reproducibility.  Author's own implementation.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from numba import njit

# --------------------------------------------------------------------------- #
#  Global style / output                                                       #
# --------------------------------------------------------------------------- #
OUTDIR = "./img"
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 15,
        "axes.labelsize": 17,
        "axes.titlesize": 18,
        "legend.fontsize": 13,
        "lines.linewidth": 2.0,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)

RNG_SEED = 20240607


# =========================================================================== #
#  PART 1 - Constrained 1d model: exact transfer matrix  + dynamics            #
# =========================================================================== #
#
#  A Myopic Nash Equilibrium (NE, "frozen configuration") of the constrained
#  model with f* = 1/2 and nearest-neighbour (range-1) interactions in 1d is a
#  chain of sigma in {0, +, -} such that *no unhappy agent can find a vacancy
#  that would make it happy*.  In 1d an occupied site is unhappy iff BOTH its
#  neighbours are of the opposite type (fraction of unlike neighbours = 1 > 1/2)
#  --- a site with at least one like (or empty) neighbour is happy.
#
#  We count NE with the Edwards "flat measure" (equal a-priori weight) using a
#  transfer matrix on triplets of consecutive spins, exactly as in the paper
#  (their 9x9 matrix). We carry the chemical potentials h (magnetisation),
#  mu (number of particles) and beta (number of unhappy sites) so that the
#  static density u_inf = d/dbeta S at beta=0 can be obtained by Legendre
#  transform of the largest eigenvalue.
# --------------------------------------------------------------------------- #

STATES = (0, 1, -1)  # 0 = vacancy, +1 / -1 = the two species


def _is_unhappy_1d(left, c, right):
    """Site c (occupied) is unhappy iff both neighbours are of the opposite
    species (its only like-fraction would be 0 > 1 - f* with f*=1/2)."""
    if c == 0:
        return False
    return (left == -c) and (right == -c)


def build_transfer_matrix(h, mu, beta):
    """Transfer matrix on triplets (s_{l-1}, s_l) -> (s_l, s_{l+1}).

    A configuration is a NE iff it contains *no unhappy site that could be made
    happy by moving to a vacancy*.  In the flat-measure static ensemble of the
    paper one restricts to configurations where unhappy sites cannot be cured,
    which (with infinite-range dynamics) means: a NE may contain unhappy sites
    of one species only if there is no vacancy at all where they would be happy.
    Following the paper we split Z = Tr T0^L + Tr T+^L + Tr T-^L, where T0
    forbids ALL unhappy sites, and T_q (q=+,-) allows unhappy sites of species q
    but forbids vacancies (no vacancy to relocate to).  Here we return the three
    9x9 matrices.
    """
    idx = {s: i for i, s in enumerate(STATES)}

    def weight(s):
        # local fugacities carried on the *current* site s_l
        w = np.exp(mu) if s != 0 else 1.0  # particle chemical potential
        w *= np.exp(h * s)  # magnetisation field
        return w

    def make(forbid_vacancy, allow_unhappy_species):
        T = np.zeros((9, 9))
        for a in STATES:  # s_{l-1}
            for b in STATES:  # s_l
                for c in STATES:  # s_{l+1}
                    row = idx[a] * 3 + idx[b]
                    col = idx[b] * 3 + idx[c]
                    if forbid_vacancy and b == 0:
                        continue
                    unhappy = _is_unhappy_1d(a, b, c)
                    if unhappy:
                        if allow_unhappy_species is None:
                            continue  # T0: no unhappy at all
                        if b != allow_unhappy_species:
                            continue  # only the allowed species may be unhappy
                    w = weight(b)
                    if unhappy:
                        w *= np.exp(beta)  # counts an unhappy site
                    T[row, col] = w
        return T

    T0 = make(forbid_vacancy=False, allow_unhappy_species=0)  # 0 -> never unhappy
    Tp = make(forbid_vacancy=True, allow_unhappy_species=1)
    Tm = make(forbid_vacancy=True, allow_unhappy_species=-1)
    return T0, Tp, Tm


def largest_eig(T):
    ev = np.linalg.eigvals(T)
    return np.max(ev.real)


def static_u_inf_1d(rho0_array, m, beta_eps=1e-3):
    """Static density of unhappy sites u_inf(rho0) for fixed magnetisation m,
    obtained from the transfer-matrix free energy by a numerical Legendre
    transform.  For each rho0 we solve for (h, mu) reproducing the prescribed
    densities rho0 and m, then estimate u_inf = dS/dbeta|_{beta=0} by a central
    finite difference of log(lambda_max)."""
    from scipy.optimize import brentq

    u_out = np.empty_like(rho0_array)

    def densities(h, mu, beta):
        T0, Tp, Tm = build_transfer_matrix(h, mu, beta)
        lams = np.array([largest_eig(T0), largest_eig(Tp), largest_eig(Tm)])
        q = int(np.argmax(lams))
        T = (T0, Tp, Tm)[q]
        # density of particles and magnetisation from numerical derivatives
        dmu = 1e-4
        dh = 1e-4
        f0 = np.log(largest_eig(T))
        Tm_ = build_transfer_matrix(h, mu + dmu, beta)[q]
        rho = (np.log(largest_eig(Tm_)) - f0) / dmu  # d logl / d mu = <N>/L
        Th_ = build_transfer_matrix(h + dh, mu, beta)[q]
        mag = (np.log(largest_eig(Th_)) - f0) / dh
        return rho, mag, q

    for k, rho0 in enumerate(rho0_array):
        target_rho = 1.0 - rho0  # particle density

        # Solve a 2D root problem (rho, m) -> (h, mu) by simple nested bisection.
        def f_mu(mu, h):
            r, _, _ = densities(h, mu, 0.0)
            return r - target_rho

        def f_h(h):
            # for this h, find mu reproducing the particle density
            try:
                mu = brentq(lambda mm: f_mu(mm, h), -20, 20, maxiter=200)
            except ValueError:
                mu = 0.0
            _, mag, _ = densities(h, mu, 0.0)
            return mag - m, mu

        # bisect on h to match magnetisation
        hs = np.linspace(-8, 8, 41)
        vals = []
        for h in hs:
            try:
                v, _ = f_h(h)
            except Exception:
                v = np.nan
            vals.append(v)
        vals = np.array(vals)
        # find a sign change
        h_star = 0.0
        for i in range(len(hs) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
                h_star = brentq(lambda h: f_h(h)[0], hs[i], hs[i + 1], maxiter=200)
                break
        else:
            h_star = hs[int(np.nanargmin(np.abs(vals)))]

        _, mu_star = f_h(h_star)

        # u_inf = dS/dbeta = d log lambda / d beta at beta=0 (per site)
        T0p, Tpp, Tmp = build_transfer_matrix(h_star, mu_star, +beta_eps)
        T0m, Tpm, Tmm = build_transfer_matrix(h_star, mu_star, -beta_eps)
        lp = max(largest_eig(T0p), largest_eig(Tpp), largest_eig(Tmp))
        lm = max(largest_eig(T0m), largest_eig(Tpm), largest_eig(Tmm))
        u_out[k] = (np.log(lp) - np.log(lm)) / (2 * beta_eps)

    return np.clip(u_out, 0.0, None)


# --------------------------------------------------------------------------- #
#  Constrained 1d dynamics  (frozen-state selection by the dynamics)           #
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _unhappy_1d(s, i):
    c = s[i]
    if c == 0:
        return False
    n = s.shape[0]
    left = s[(i - 1) % n]
    right = s[(i + 1) % n]
    return (left == -c) and (right == -c)


@njit(cache=True)
def constrained_dynamics_1d(s, max_sweeps, seed):
    """Constrained ('solid') dynamics: an unhappy agent is swapped with a random
    vacancy iff the move makes it happy.  Runs until frozen (a full sweep with
    no accepted move) or max_sweeps.  Returns the final density of unhappy
    sites."""
    np.random.seed(seed)
    n = s.shape[0]
    for _ in range(max_sweeps):
        moved = False
        for _ in range(n):
            i = np.random.randint(n)
            if s[i] == 0:
                continue
            if not _unhappy_1d(s, i):
                continue
            # try a random vacancy
            for _try in range(20):
                j = np.random.randint(n)
                if s[j] != 0:
                    continue
                # would the agent be happy at j? happy iff at least one neighbour
                # is not of the opposite type
                c = s[i]
                left = s[(j - 1) % n]
                right = s[(j + 1) % n]
                happy_here = not ((left == -c) and (right == -c))
                if happy_here:
                    s[j] = c
                    s[i] = 0
                    moved = True
                    break
        if not moved:
            break
    # measure unhappy density
    u = 0
    occ = 0
    for i in range(n):
        if s[i] != 0:
            occ += 1
            if _unhappy_1d(s, i):
                u += 1
    return u / n


def dynamic_u_inf_1d(rho0_array, m, L=8000, sweeps=250, reps=4):
    rng = np.random.default_rng(RNG_SEED)
    out = np.empty_like(rho0_array)
    for k, rho0 in enumerate(rho0_array):
        nocc = int(round((1 - rho0) * L))
        nplus = int(round((1 + m) / 2 * nocc))
        nminus = nocc - nplus
        acc = 0.0
        for r in range(reps):
            s = np.zeros(L, dtype=np.int64)
            occ_pos = rng.choice(L, size=nocc, replace=False)
            species = np.array([1] * nplus + [-1] * nminus)
            rng.shuffle(species)
            s[occ_pos] = species
            acc += constrained_dynamics_1d(s, sweeps, int(rng.integers(1 << 30)))
        out[k] = acc / reps
    return out


# =========================================================================== #
#  PART 2 - Unconstrained 1d model: interface-density scaling collapse         #
# =========================================================================== #
@njit(cache=True)
def _happy_unconstrained_1d(s, i, c):
    """Would species c be happy / not-worse at site i (i must be vacant or the
    agent's own site)?  Returns the number of like+empty neighbours used to
    compare utilities; here utility = 1 if at least one neighbour is not of the
    opposite type."""
    n = s.shape[0]
    left = s[(i - 1) % n]
    right = s[(i + 1) % n]
    unlike = (left == -c) + (right == -c)
    return unlike  # 0,1,2  ; happy (utility 1) iff unlike < 2  (f*=1/2)


@njit(cache=True)
def unconstrained_dynamics_1d(s, n_steps, sample_times, seed):
    """Unconstrained ('liquid') dynamics in 1d with *infinite-range* moves.

    A random agent is relocated to a random vacancy provided its utility does
    not decrease.  Vacancies are kept in an explicit list so that every step is
    a genuine move attempt (this is the infinite-range prescription of the
    paper; naive rejection sampling would waste ~(1-rho0) of the steps and
    introduce a spurious rho0-dependent time scale).  The interface density
    n(t) = fraction of neighbouring pairs of opposite type is recorded at the
    prescribed (sorted) sample step indices."""
    np.random.seed(seed)
    n = s.shape[0]
    occ = np.where(s != 0)[0].astype(np.int64)
    vac = np.where(s == 0)[0].astype(np.int64)
    nocc = occ.shape[0]
    nvac = vac.shape[0]
    nrec = sample_times.shape[0]
    rec = np.empty(nrec, dtype=np.float64)
    ri = 0
    for step in range(n_steps):
        if ri < nrec and step == sample_times[ri]:
            cnt = 0
            for i in range(n):
                a = s[i]
                b = s[(i + 1) % n]
                if a != 0 and b != 0 and a != b:
                    cnt += 1
            rec[ri] = cnt / n
            ri += 1
        if nvac == 0:
            continue
        # pick a random occupied site and a random vacancy (both guaranteed)
        ko = np.random.randint(nocc)
        a = occ[ko]
        c = s[a]
        la = s[(a - 1) % n]
        ra = s[(a + 1) % n]
        # utility with f*=1/2 using the fraction of OCCUPIED neighbours:
        # unhappy iff 2*(unlike) > (occupied neighbours).
        occ_a = (la != 0) + (ra != 0)
        unl_a = (la == -c) + (ra == -c)
        u_old = 0 if (occ_a > 0 and 2 * unl_a > occ_a) else 1
        kv = np.random.randint(nvac)
        b = vac[kv]
        lb = s[(b - 1) % n]
        rb = s[(b + 1) % n]
        occ_b = (lb != 0) + (rb != 0)
        unl_b = (lb == -c) + (rb == -c)
        u_new = 0 if (occ_b > 0 and 2 * unl_b > occ_b) else 1
        if u_new >= u_old:
            s[a] = 0
            s[b] = c
            occ[ko] = b
            vac[kv] = a
    # fill any remaining records
    while ri < nrec:
        cnt = 0
        for i in range(n):
            aa = s[i]
            bb = s[(i + 1) % n]
            if aa != 0 and bb != 0 and aa != bb:
                cnt += 1
        rec[ri] = cnt / n
        ri += 1
    return rec


def run_scaling_1d():
    rng = np.random.default_rng(RNG_SEED)
    L = 20000
    rho0_list = [1e-3, 3e-3, 1e-2, 3e-2]
    n_steps = 120_000_000
    # logarithmic sample steps (time in sweeps = step / L)
    sample = np.unique(np.logspace(np.log10(200), np.log10(n_steps - 1), 55).astype(np.int64))
    curves = []
    for rho0 in rho0_list:
        nocc = int(round((1 - rho0) * L))
        s = np.zeros(L, dtype=np.int64)
        occ_pos = rng.choice(L, size=nocc, replace=False)
        species = rng.integers(0, 2, size=nocc) * 2 - 1  # +-1, m=0 on average
        s[occ_pos] = species
        rec = unconstrained_dynamics_1d(s, n_steps, sample, int(rng.integers(1 << 30)))
        # time in "sweeps" = steps / L
        t = sample / L
        curves.append((rho0, t, rec))
    return curves


# =========================================================================== #
#  PART 3 - Unconstrained 2d model: coarsening + phase diagram                 #
# =========================================================================== #
@njit(cache=True)
def _count_unlike_2d(grid, i, j, c):
    """Number of Moore neighbours of opposite species to c around (i,j) (torus).
    Empty sites do not count as unlike."""
    L = grid.shape[0]
    unlike = 0
    total = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            v = grid[(i + di) % L, (j + dj) % L]
            if v != 0:
                total += 1
                if v == -c:
                    unlike += 1
    return unlike, total


@njit(cache=True)
def _utility_2d(grid, i, j, c, fstar):
    """Utility 1 if fraction of unlike (occupied) neighbours <= fstar, else 0.
    If the agent has no occupied neighbour it is considered happy (utility 1)."""
    unlike, total = _count_unlike_2d(grid, i, j, c)
    if total == 0:
        return 1
    frac = unlike / total
    return 1 if frac <= fstar else 0


@njit(cache=True)
def unconstrained_dynamics_2d(grid, n_steps, fstar, seed):
    """Unconstrained ('liquid') 2d dynamics: a random agent relocates to a
    random vacancy if its utility does not decrease."""
    np.random.seed(seed)
    L = grid.shape[0]
    occ_i = np.where(grid != 0)[0]  # placeholder, recompute below
    # build occupied list
    oi = []
    oj = []
    for i in range(L):
        for j in range(L):
            if grid[i, j] != 0:
                oi.append(i)
                oj.append(j)
    oi = np.array(oi)
    oj = np.array(oj)
    nocc = oi.shape[0]
    for _ in range(n_steps):
        k = np.random.randint(nocc)
        i = oi[k]
        j = oj[k]
        c = grid[i, j]
        u_old = _utility_2d(grid, i, j, c, fstar)
        # random vacancy
        for _try in range(8):
            bi = np.random.randint(L)
            bj = np.random.randint(L)
            if grid[bi, bj] != 0:
                continue
            grid[i, j] = 0
            u_new = _utility_2d(grid, bi, bj, c, fstar)
            if u_new >= u_old:
                grid[bi, bj] = c
                oi[k] = bi
                oj[k] = bj
            else:
                grid[i, j] = c  # revert
            break
    return grid


@njit(cache=True)
def interface_density_2d(grid):
    """Fraction of nearest-neighbour (von Neumann) bonds joining occupied sites
    of opposite species -- a proxy for total domain-wall length per site."""
    L = grid.shape[0]
    cnt = 0
    tot = 0
    for i in range(L):
        for j in range(L):
            a = grid[i, j]
            if a == 0:
                continue
            r = grid[i, (j + 1) % L]
            d = grid[(i + 1) % L, j]
            if r != 0:
                tot += 1
                if r == -a:
                    cnt += 1
            if d != 0:
                tot += 1
                if d == -a:
                    cnt += 1
    if tot == 0:
        return 0.0
    return cnt / (L * L)


def init_grid_2d(L, rho0, m, rng):
    grid = np.zeros((L, L), dtype=np.int64)
    nsite = L * L
    nocc = int(round((1 - rho0) * nsite))
    nplus = int(round((1 + m) / 2 * nocc))
    nminus = nocc - nplus
    flat = np.zeros(nsite, dtype=np.int64)
    pos = rng.choice(nsite, size=nocc, replace=False)
    species = np.array([1] * nplus + [-1] * nminus)
    rng.shuffle(species)
    flat[pos] = species
    return flat.reshape(L, L)


def run_snapshots_2d():
    rng = np.random.default_rng(RNG_SEED)
    L = 100
    rho0 = 0.05
    grid = init_grid_2d(L, rho0, 0.0, rng)
    snaps = [grid.copy()]
    times = [0]
    schedule = [3, 12, 60, 300]  # in sweeps (1 sweep = L*L steps)
    done = 0
    for target in schedule:
        steps = (target - done) * L * L
        unconstrained_dynamics_2d(grid, steps, 0.5, int(rng.integers(1 << 30)))
        done = target
        snaps.append(grid.copy())
        times.append(target)
    return snaps, times, L, rho0


def run_coarsening_2d():
    rng = np.random.default_rng(RNG_SEED + 1)
    L = 120
    sweeps_max = 1500
    sample = np.unique(np.logspace(0, np.log10(sweeps_max), 22).astype(np.int64))
    results = {}
    for rho0 in (0.10, 0.30, 0.45):
        grid = init_grid_2d(L, rho0, 0.0, rng)
        nvals = []
        done = 0
        for target in sample:
            steps = int((target - done) * L * L)
            if steps > 0:
                unconstrained_dynamics_2d(
                    grid, steps, 0.5, int(rng.integers(1 << 30))
                )
                done = target
            n_if = interface_density_2d(grid)
            nvals.append(n_if)
        results[rho0] = (sample.astype(float), np.array(nvals))
    return results, L


def run_phase_diagram_2d():
    """ORIGINAL EXTENSION: 2d phase diagram in (rho0, f*).

    Order parameter: 1 - n_final / n_random, i.e. how much the domain-wall
    density has dropped from its random initial value.  ~0 means disordered
    (no segregation), ~1 means strongly segregated (few interfaces)."""
    rng = np.random.default_rng(RNG_SEED + 2)
    L = 50
    sweeps = 400
    rho0_vals = np.linspace(0.04, 0.6, 13)
    fstar_vals = np.linspace(0.1, 0.9, 13)
    order = np.zeros((fstar_vals.size, rho0_vals.size))
    reps = 1
    for a, fstar in enumerate(fstar_vals):
        for b, rho0 in enumerate(rho0_vals):
            acc = 0.0
            for _ in range(reps):
                grid = init_grid_2d(L, rho0, 0.0, rng)
                n0 = interface_density_2d(grid)
                unconstrained_dynamics_2d(
                    grid, sweeps * L * L, fstar, int(rng.integers(1 << 30))
                )
                n1 = interface_density_2d(grid)
                acc += 1.0 - (n1 / n0 if n0 > 0 else 0.0)
            order[a, b] = acc / reps
    return rho0_vals, fstar_vals, order


# =========================================================================== #
#  Plotting                                                                    #
# =========================================================================== #
def plot_static_1d():
    print("[1/5] constrained 1d static u_inf(rho0) ...")
    rho0 = np.logspace(-3.2, -0.05, 16)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    colors = {0.2: "#1f77b4", 0.4: "#d62728"}
    for m in (0.2, 0.4):
        u_dyn = dynamic_u_inf_1d(rho0, m)
        ax.plot(
            rho0,
            u_dyn,
            "o",
            ms=6,
            color=colors[m],
            label=fr"$m={m}$ (dynamics)",
            zorder=3,
        )
    # exact transfer-matrix curves (smooth)
    rho0_tm = np.logspace(-3.2, -0.05, 16)
    for m in (0.2, 0.4):
        try:
            u_tm = static_u_inf_1d(rho0_tm, m)
            ax.plot(
                rho0_tm,
                u_tm,
                "-",
                color=colors[m],
                alpha=0.9,
                label=fr"$m={m}$ (transfer matrix)",
            )
        except Exception as exc:  # pragma: no cover
            print("   transfer-matrix branch failed:", exc)
    ax.set_xscale("log")
    ax.set_xlabel(r"vacancy density $\rho_0$")
    ax.set_ylabel(r"$u_\infty(\rho_0)$")
    ax.set_title("Constrained 1d model: frozen unhappy density")
    ax.legend(frameon=True)
    fig.savefig(os.path.join(OUTDIR, "fig_static_1d.pdf"))
    plt.close(fig)


def plot_scaling_1d(curves):
    print("[2/5] unconstrained 1d scaling collapse ...")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    ax0, ax1 = axes
    cmap = plt.cm.viridis(np.linspace(0.1, 0.85, len(curves)))
    for (rho0, t, rec), col in zip(curves, cmap):
        ax0.loglog(t, rec, "-o", ms=4, color=col, label=fr"$\rho_0={rho0:g}$")
    ax0.set_xlabel(r"time $t$ (sweeps)")
    ax0.set_ylabel(r"interface density $n(t)$")
    ax0.set_title("Raw interface decay")
    ax0.legend()
    # scaling collapse: n/rho0 vs rho0 * t^{1/2}
    for (rho0, t, rec), col in zip(curves, cmap):
        x = rho0 * np.sqrt(t)
        y = rec / rho0
        ax1.loglog(x, y, "-o", ms=4, color=col, label=fr"$\rho_0={rho0:g}$")
    xref = np.logspace(-2.3, -0.4, 50)
    ax1.loglog(xref, 0.4 * xref ** (-1.0), "k--", lw=1.6, label=r"$\psi(x)\sim x^{-1}$")
    ax1.set_xlabel(r"scaling variable $\rho_0\,t^{1/2}$")
    ax1.set_ylabel(r"$n(t)/\rho_0=\psi(\rho_0 t^{1/2})$")
    ax1.set_title(r"Data collapse  ($\delta=1,\ \Delta=2,\ z=2$)")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_scaling_1d.pdf"))
    plt.close(fig)


def plot_snapshots_2d(snaps, times, L, rho0):
    print("[3/5] 2d coarsening snapshots ...")
    cmap = ListedColormap(["#d62728", "#ffffff", "#1f77b4"])  # -1, 0, +1
    fig, axes = plt.subplots(1, len(snaps), figsize=(3.0 * len(snaps), 3.3))
    for ax, g, tt in zip(axes, snaps, times):
        ax.imshow(g, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(fr"$t={tt}$")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        fr"Unconstrained 2d dynamics, $L={L}$, $\rho_0={rho0}$, $f^*=1/2$:"
        " spontaneous segregation",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_snapshots_2d.pdf"))
    plt.close(fig)


def plot_coarsening_2d(results, L):
    print("[4/5] 2d coarsening law L(t) ...")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    cmap = plt.cm.plasma(np.linspace(0.1, 0.8, len(results)))
    for (rho0, (t, n_if)), col in zip(sorted(results.items()), cmap):
        # characteristic domain length ~ 1 / interface density
        Lc = 1.0 / np.maximum(n_if, 1e-9)
        ax.loglog(t, Lc, "-o", ms=5, color=col, label=fr"$\rho_0={rho0:g}$")
    tref = np.logspace(0.2, 3.2, 50)
    ax.loglog(tref, 1.3 * tref ** 0.5, "k--", lw=1.7, label=r"$L\sim t^{1/2}$ ($z=2$)")
    ax.set_xlabel(r"time $t$ (sweeps)")
    ax.set_ylabel(r"characteristic length $L(t)\propto 1/n(t)$")
    ax.set_title("2d coarsening: growth below / arrest above void percolation")
    ax.legend()
    fig.savefig(os.path.join(OUTDIR, "fig_coarsening_2d.pdf"))
    plt.close(fig)


def plot_phase_diagram_2d(rho0_vals, fstar_vals, order):
    print("[5/5] 2d phase diagram (original extension) ...")
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    R, F = np.meshgrid(rho0_vals, fstar_vals)
    pc = ax.pcolormesh(R, F, order, cmap="viridis", shading="auto", vmin=0, vmax=1)
    cs = ax.contour(R, F, order, levels=[0.4, 0.6, 0.8], colors="white", linewidths=1.3)
    ax.clabel(cs, inline=True, fontsize=11, fmt="%.1f")
    ax.axvline(0.407, color="red", ls="--", lw=2.0)
    ax.text(0.417, 0.13, "void percolation\n$\\rho_0\\simeq0.41$", color="red", fontsize=12)
    ax.axhline(0.5, color="orange", ls=":", lw=2.0)
    ax.text(0.05, 0.52, "Schelling $f^*=1/2$", color="orange", fontsize=12)
    cb = fig.colorbar(pc, ax=ax)
    cb.set_label(r"segregation order parameter $1-n_{\rm fin}/n_{\rm rnd}$")
    ax.set_xlabel(r"vacancy density $\rho_0$")
    ax.set_ylabel(r"tolerance threshold $f^*$")
    ax.set_title("Original extension: phase diagram of the 2d model")
    ax.grid(False)
    fig.savefig(os.path.join(OUTDIR, "fig_phase_2d.pdf"))
    plt.close(fig)

def run_percolation_arrest_2d():
    """
    Tests the coarsening behavior across the dynamic void percolation boundary.
    Expects L(t) ~ t^{1/2} for rho0 < 0.45 (growth).
    Expects L(t) -> constant for rho0 > 0.50 (arrest).
    """
    rng = np.random.default_rng(RNG_SEED + 3)
    L = 300  # Slightly larger to delay finite-size effects for the growing clusters
    sweeps_max = 2000
    sample = np.unique(np.logspace(0, np.log10(sweeps_max), 30).astype(np.int64))
    
    # Span from deep in the coarsening regime to deep in the arrested regime
    test_rhos = [0.20, 0.40, 0.48, 0.55, 0.65]
    results = {}
    
    print(f"Running percolation arrest test for L={L}...")
    for rho0 in test_rhos:
        print(f"  Simulating rho0 = {rho0}...")
        grid = init_grid_2d(L, rho0, 0.0, rng)
        nvals = []
        done = 0
        for target in sample:
            steps = int((target - done) * L * L)
            if steps > 0:
                unconstrained_dynamics_2d(
                    grid, steps, 0.5, int(rng.integers(1 << 30))
                )
                done = target
            n_if = interface_density_2d(grid)
            nvals.append(n_if)
        results[rho0] = (sample.astype(float), np.array(nvals))
        
    return results, L

def plot_percolation_arrest_2d(results, L):
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    
    # Use a diverging colormap to distinguish below/above threshold
    cmap = plt.cm.coolwarm(np.linspace(0.0, 1.0, len(results)))
    
    for (rho0, (t, n_if)), col in zip(sorted(results.items()), cmap):
        Lc = 1.0 / np.maximum(n_if, 1e-9)
        
        # Highlight regimes in the legend
        if rho0 < 0.45:
            label = fr"$\rho_0={rho0:.2f}$ (Coarsening)"
            ls = "-"
        elif rho0 > 0.50:
            label = fr"$\rho_0={rho0:.2f}$ (Arrested)"
            ls = "-."
        else:
            label = fr"$\rho_0={rho0:.2f}$ (Boundary)"
            ls = "--"
            
        ax.loglog(t, Lc, marker="o", ms=4, linestyle=ls, color=col, label=label)
        
    # Reference line for z=2 coarsening
    tref = np.logspace(0.5, 3.2, 50)
    ax.loglog(tref, 1.5 * tref ** 0.5, "k--", lw=2.0, label=r"$L \sim t^{1/2}$ ($z=2$)")
    
    ax.set_xlabel(r"time $t$ (sweeps)")
    ax.set_ylabel(r"characteristic length $L(t) \propto 1/n(t)$")
    ax.set_title("Domain Growth vs. Arrest via Void Percolation")
    ax.legend(loc="lower right", fontsize=11)
    
    out_path = os.path.join(OUTDIR, "fig_percolation_arrest_2d.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved percolation arrest figure to: {out_path}")


# =========================================================================== #
def main():
    np.random.seed(RNG_SEED)
    plot_static_1d()

    # curves = run_scaling_1d()
    # plot_scaling_1d(curves)

    # snaps, times, L2, rho02 = run_snapshots_2d()
    # plot_snapshots_2d(snaps, times, L2, rho02)

    # results, Lc = run_coarsening_2d()
    # plot_coarsening_2d(results, Lc)

    # rho0_vals, fstar_vals, order = run_phase_diagram_2d()
    # plot_phase_diagram_2d(rho0_vals, fstar_vals, order)
    # New Percolation Test
    results_arrest, L_arrest = run_percolation_arrest_2d()
    plot_percolation_arrest_2d(results_arrest, L_arrest)

    print("All figures written to:", OUTDIR)


if __name__ == "__main__":
    main()

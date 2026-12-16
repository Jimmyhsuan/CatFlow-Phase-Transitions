import numpy as np
import torch
import torch.nn.functional as F


class SpinDistributionStats:
    """
    Collect equilibrium statistics from generated spin configurations.

    Input shape:
        [n_samples, L, L]

    Ising labels:
        -1, +1

    Potts labels:
        0, 1, ..., q-1

    One instance corresponds to one (T, L, model).
    """

    def __init__(
        self,
        kind: str,
        L: int,
        J: float = 1.0,
        q: int | None = None,
    ):
        if kind not in ("ising", "potts"):
            raise ValueError("kind must be 'ising' or 'potts'")

        if kind == "potts" and (q is None or q < 2):
            raise ValueError("Potts requires q >= 2")

        if not isinstance(L, int) or L <= 0:
            raise ValueError("L must be a positive integer")
        if not np.isfinite(J):
            raise ValueError("J must be finite")

        self.kind = kind
        self.L = L
        self.J = J
        self.q = q

        self.e_samples = []
        self.m_samples = []

        self.n_samples = 0
        self.site_spin_sum = torch.zeros((L, L), dtype=torch.float64)

        # Accumulate the full 2D correlation function.
        self.corr_sum = torch.zeros(
            (L, L), dtype=torch.float64
        )

        if kind == "potts":
            self.occ_sum = torch.zeros(
                q, dtype=torch.float64
            )
            self.occ_sq_sum = torch.zeros(
                q, dtype=torch.float64
            )

    @torch.no_grad()
    def update(self, spins: torch.Tensor):
        """
        Process a batch of discrete configurations.

        spins: [B, L, L]
        """

        if spins.ndim != 3 or spins.shape[-2:] != (
            self.L, self.L
        ):
            raise ValueError(
                f"Expected [batch, {self.L}, {self.L}]"
            )

        B = spins.shape[0]
        N = self.L * self.L

        if B == 0:
            return

        # ---------------------------------------
        # Ising model
        # ---------------------------------------

        if self.kind == "ising":

            if not torch.all(
                (spins == -1) | (spins == 1)
            ):
                raise ValueError(
                    "Ising labels must be -1 or +1"
                )

            s = spins.to(torch.float32)

            bonds = (
                s * s.roll(-1, -1)
                + s * s.roll(-1, -2)
            )

            # Signed magnetization per spin.
            sample_observables = compute_ising_sample_observables(s, self.J)
            m = sample_observables["magnetization_per_spin"]
            self.site_spin_sum += s.double().sum(dim=0).cpu()

            signal = s

        # ---------------------------------------
        # Potts model
        # ---------------------------------------

        else:

            valid = (
                (spins >= 0)
                & (spins < self.q)
                & (spins == spins.long())
            )

            if not torch.all(valid):
                raise ValueError(
                    "Potts labels must be integers 0...q-1"
                )

            s = spins.long()

            bonds = (
                (s == s.roll(-1, -1)).float()
                + (s == s.roll(-1, -2)).float()
            )

            # [B, q, L, L]
            signal = F.one_hot(
                s, self.q
            ).permute(0, 3, 1, 2).float()

            # Occupancy fraction of each category.
            occ = signal.mean(dim=(-2, -1))

            # Majority-state order parameter.
            m = (
                self.q * occ.max(dim=1).values - 1
            ) / (self.q - 1)

            self.occ_sum += (
                occ.double().sum(dim=0).cpu()
            )

            self.occ_sq_sum += (
                occ.double().square().sum(dim=0).cpu()
            )

        # ---------------------------------------
        # Energy per spin
        # ---------------------------------------

        e = (sample_observables["energy_per_spin"]
             if self.kind == "ising" else -self.J * bonds.mean(dim=(-2, -1)))

        # ---------------------------------------
        # Periodic spatial correlation via FFT
        # ---------------------------------------

        fft = torch.fft.fftn(
            signal, dim=(-2, -1)
        )

        corr_each = torch.fft.ifftn(
            fft.abs().square(),
            dim=(-2, -1)
        ).real / N

        if self.kind == "potts":
            # Sum correlations over categorical states.
            corr_each = corr_each.sum(dim=1)

        # Sum over samples; do not subtract
        # the disconnected contribution yet.
        self.corr_sum += (
            corr_each.double().sum(dim=0).cpu()
        )

        # ---------------------------------------
        # Store small per-configuration quantities
        # ---------------------------------------

        self.e_samples.extend(
            e.double().cpu().tolist()
        )

        self.m_samples.extend(
            m.double().cpu().tolist()
        )

        self.n_samples += B

    def result(self, T: float):
        """
        Return distributions and connected correlations.
        """

        if self.n_samples == 0 or not np.isfinite(T) or T <= 0:
            raise ValueError("Need samples and T > 0")

        N = self.L * self.L

        e = np.asarray(self.e_samples)
        m = np.asarray(self.m_samples)

        raw = (
            self.corr_sum / self.n_samples
        ).numpy()

        # ---------------------------------------
        # Connected correlation
        # ---------------------------------------

        if self.kind == "ising":

            mean_spin_map = (self.site_spin_sum / self.n_samples).numpy()
            mean_fft = np.fft.fftn(mean_spin_map)
            disconnected = np.fft.ifftn(np.abs(mean_fft)**2).real / N
            C = raw - disconnected

            chi_from_variance = (
                N
                * (np.mean(m**2) - np.mean(m)**2)
                / T
            )

        else:

            occ_mean = (
                self.occ_sum / self.n_samples
            ).numpy()

            occ_sq_mean = (
                self.occ_sq_sum / self.n_samples
            ).numpy()

            C = (
                self.q / (self.q - 1)
            ) * (
                raw - np.sum(occ_mean**2)
            )

            chi_from_variance = (
                N
                * self.q / (self.q - 1)
                * (
                    occ_sq_mean.sum()
                    - np.sum(occ_mean**2)
                )
                / T
            )

        # ---------------------------------------
        # Susceptibility consistency check
        # ---------------------------------------

        chi_from_correlations = C.sum() / T

        if not np.isclose(
            chi_from_variance,
            chi_from_correlations,
            rtol=1e-4,
            atol=2e-4,
        ):
            raise AssertionError(
                "Correlation-susceptibility sum rule failed"
            )

        # ---------------------------------------
        # Axial correlation C(r)
        # ---------------------------------------

        r = np.arange(self.L // 2 + 1)

        C_axis = 0.5 * (
            C[0, r] + C[r, 0]
        )

        # ---------------------------------------
        # Specific heat
        # ---------------------------------------

        specific_heat = (
            N * e.var(ddof=0) / T**2
        )

        extra = {}
        if self.kind == "ising":
            if self.L > 1 and not np.isclose(e.mean(), -self.J*(raw[1, 0]+raw[0, 1]), rtol=1e-5, atol=1e-6):
                raise AssertionError("Energy-correlation identity failed")
            extra = compute_ising_thermodynamics(e, m, self.L, T)
            radial = radial_average_pbc(C)
            extra.update(
                energy_total=e*N, magnetization_total=m*N,
                G_2d=raw, mean_spin_map=mean_spin_map,
                connected_convention="site_mean", schema_version=2,
                r_radial=radial["r"], C_radial=radial["shell_mean"],
                shell_count=radial["shell_count"],
            )
        return {
            **extra,
            "energy_per_spin": e,
            "magnetization_per_spin": m,
            "r": r,
            "C_axis": C_axis,
            "C_2d": C,
            "chi_connected": chi_from_variance,
            "chi_from_C": chi_from_correlations,
            "specific_heat_per_spin": specific_heat,
        }

def save_spin_distribution(spins, T, path, *, kind="ising", J=1.0, q=None, batch_size=64, export_csv=True,
                           metadata=None):
    """Measure one temperature's [samples, L, L] spins and save an NPZ.

    Physical Ising spins must already be ±1. No configurations are saved.
    Call separately for every temperature and independent experimental run.
    Returns the output Path; existing files at that path are replaced.
    """
    from pathlib import Path

    if spins.ndim != 3 or spins.shape[-2] != spins.shape[-1]:
        raise ValueError("Expected square configurations [samples, L, L]")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    stats = SpinDistributionStats(kind=kind, L=spins.shape[-1], J=J, q=q)
    for batch in spins.split(batch_size):
        stats.update(batch)
    result = stats.result(float(T))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, **result, temperature=float(T), L=stats.L, J=J,
        kind=kind, q=q if q is not None else 0, n_samples=stats.n_samples,
        **(metadata or {}),
    )
    if export_csv and kind == "ising":
        export_ising_csv({**result, "temperature": float(T), "L": stats.L, "J": J, "n_samples": stats.n_samples}, output)
    return output


@torch.no_grad()
def compute_ising_sample_observables(spins, J=1.0):
    """Physical ±1 spins [..., L, L]; preserve all leading sample dimensions."""
    if spins.ndim < 3 or spins.shape[-2] != spins.shape[-1]:
        raise ValueError("Expected [..., L, L] square configurations")
    if not torch.all((spins == -1) | (spins == 1)):
        raise ValueError("Ising labels must be -1 or +1")
    s = spins.to(torch.float64)
    N = s.shape[-1]**2
    E = -J * (s*s.roll(-1, -1) + s*s.roll(-1, -2)).sum(dim=(-2, -1))
    M = s.sum(dim=(-2, -1))
    return dict(energy_total=E, magnetization_total=M,
                energy_per_spin=E/N, magnetization_per_spin=M/N)


@torch.no_grad()
def compute_ising_d2(spins, J=1.0):
    """Signed covariance D2 for one temperature, from [samples, L, L] spins.

    Uses total energy and per-spin magnetization in float64. This is a
    Boltzmann logarithmic derivative for equilibrated MC, a proxy for CatFlow.
    Returned moments are point estimates, not autocorrelation-aware errors.
    """
    if spins.ndim != 3 or spins.shape[0] == 0:
        raise ValueError("Expected nonempty [samples, L, L] configurations")
    if not np.isfinite(J) or J <= 0:
        raise ValueError("J must be finite and positive")
    sums = torch.zeros(3, dtype=torch.float64, device=spins.device)
    for batch in spins.split(256):
        obs = compute_ising_sample_observables(batch, J)
        energy = obs['energy_total']
        m2 = obs['magnetization_per_spin'].square()
        sums += torch.stack((energy.sum(), m2.sum(), (energy * m2).sum()))
    mean_e, mean_m2, mean_em2 = (sums / spins.shape[0]).cpu().tolist()
    valid = mean_m2 > 0
    return dict(D2=mean_e - mean_em2 / mean_m2 if valid else float('nan'),
                E_total_mean=mean_e, m2_mean=mean_m2, E_m2_mean=mean_em2,
                n_samples=int(spins.shape[0]),
                D2_status='ok' if valid else 'zero_m2')


def compute_ising_thermodynamics(e_samples, m_samples, L, T):
    e, m = np.asarray(e_samples), np.asarray(m_samples)
    if e.ndim != 1 or m.shape != e.shape or not e.size or not np.isfinite(T) or T <= 0:
        raise ValueError("Need matching nonempty 1D samples and finite T > 0")
    return dict(mean_energy_per_spin=e.mean(), mean_abs_magnetization=np.abs(m).mean(),
                mean_signed_magnetization=m.mean(), chi_connected=L**2*m.var(ddof=0)/T,
                chi_abs=L**2*(np.mean(m*m)-np.abs(m).mean()**2)/T,
                specific_heat_per_spin=L**2*e.var(ddof=0)/T**2)


def compute_histogram_distribution(values, bin_edges):
    values, edges = np.asarray(values), np.asarray(bin_edges)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Need finite nonempty 1D samples")
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Bin edges must be finite and strictly increasing")
    counts, edges = np.histogram(values, bins=edges)
    if counts.sum() != values.size:
        raise ValueError("Bins must cover all samples")
    mass = counts / values.size
    return dict(bin_edges=edges, counts=counts, probability_mass=mass, density=mass/np.diff(edges))


def compute_empirical_pmf(values):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Need finite nonempty 1D samples")
    support, counts = np.unique(values, return_counts=True)
    return dict(values=support, counts=counts, probability_mass=counts/values.size)


def compute_js_divergence(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.ndim != 1 or p.shape != q.shape or not p.size:
        raise ValueError("Probability vectors must have the same nonempty shape")
    for a in (p, q):
        if not np.isfinite(a).all() or np.any(a < 0) or not np.isclose(a.sum(), 1):
            raise ValueError("Expected normalized probability masses")
    midpoint = (p+q)/2
    return sum(0.5*np.sum(a[a > 0]*np.log(a[a > 0]/midpoint[a > 0])) for a in (p, q))


def radial_average_pbc(C_2d):
    C = np.asarray(C_2d, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not C.size or not np.isfinite(C).all():
        raise ValueError("Need a finite square correlation map")
    L = C.shape[0]
    d = np.minimum(np.arange(L), L-np.arange(L))
    r2, inverse = np.unique((d[:, None]**2+d[None, :]**2).ravel(), return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=C.ravel())
    return dict(r=np.sqrt(r2), shell_count=counts, shell_sum=sums, shell_mean=sums/counts)


def compare_ising_ensembles(mc, cf, bins=60):
    """Compare matching NPZ dictionaries; errors always mean CatFlow minus MC."""
    for key in ("L", "temperature", "J"):
        if not np.isclose(mc[key], cf[key]):
            raise ValueError(f"Ensemble metadata mismatch: {key}")
    for result in (mc, cf):
        if str(result.get("kind", "")) != "ising":
            raise ValueError("Comparison requires Ising results")
    convention = str(mc.get("connected_convention", "global_mean"))
    if convention != str(cf.get("connected_convention", "global_mean")):
        raise ValueError("Connected correlation conventions differ; regenerate both ensembles")
    T, L = float(mc["temperature"]), int(mc["L"])
    if T <= 0 or not np.isfinite(T):
        raise ValueError("Need finite T > 0")
    delta = np.asarray(cf["C_2d"])-np.asarray(mc["C_2d"])
    if delta.shape != (L, L):
        raise ValueError("Correlation shape does not match L")
    radial = radial_average_pbc(delta)
    out = dict(r=radial["r"], shell_count=radial["shell_count"],
               delta_C_2d=delta, delta_C_radial=radial["shell_mean"],
               shell_chi_error=radial["shell_sum"]/T,
               delta_chi_R=np.cumsum(radial["shell_sum"])/T)
    summaries = [compute_ising_thermodynamics(a["energy_per_spin"], a["magnetization_per_spin"], L, T) for a in (mc, cf)]
    for key in ("mean_energy_per_spin", "mean_abs_magnetization", "chi_connected"):
        out["delta_"+key] = summaries[1][key]-summaries[0][key]
    for key, prefix in (("energy_per_spin", "energy"), ("magnetization_per_spin", "magnetization")):
        edges = np.histogram_bin_edges(np.concatenate([mc[key], cf[key]]), bins=bins)
        a, b = [compute_histogram_distribution(x[key], edges) for x in (mc, cf)]
        out[prefix+"_bin_edges"] = edges
        for label, hist in (("mc", a), ("cf", b)):
            out[prefix+"_"+label+"_mass"] = hist["probability_mass"]
            out[prefix+"_"+label+"_density"] = hist["density"]
        out["js_"+prefix] = compute_js_divergence(a["probability_mass"], b["probability_mass"])
    if not np.isclose(out["delta_chi_R"][-1], out["delta_chi_connected"], rtol=1e-4, atol=2e-4):
        raise AssertionError("Cumulative susceptibility identity failed")
    return out


def export_ising_csv(result, path):
    """Export one ensemble's summary, per-sample values and radial correlations."""
    from pathlib import Path
    import pandas as pd
    base = Path(path).with_suffix("")
    metadata = {k: result[k] for k in ("temperature", "L", "J", "n_samples")}
    pd.DataFrame({**metadata, "energy_total": result["energy_total"],
                  "magnetization_total": result["magnetization_total"],
                  "energy_per_spin": result["energy_per_spin"],
                  "magnetization_per_spin": result["magnetization_per_spin"]}).to_csv(str(base)+"_samples.csv", index=False)
    pd.DataFrame({**metadata, "r": result["r_radial"], "C_radial": result["C_radial"],
                  "shell_count": result["shell_count"]}).to_csv(str(base)+"_correlation.csv", index=False)
    keys = ("mean_energy_per_spin", "mean_abs_magnetization", "mean_signed_magnetization",
            "chi_connected", "chi_abs", "chi_from_C", "specific_heat_per_spin", "connected_convention")
    pd.DataFrame([{**metadata, **{k: result[k] for k in keys}}]).to_csv(str(base)+"_summary.csv", index=False)

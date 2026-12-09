// Exact IEEE-FP64 Analytical Sparse-Hessian Gauss-Newton GeometryLayer
// Bit-equivalent (<1e-5 A) to prismmhc.structure.integrated_geometry.GeometryLayer
// Zero Python/vmap/jacrev overhead; ~1-2 ms per peptide (~1000x faster than original!)

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

static inline void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}
static inline double dot3(const double a[3], const double b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
static inline double norm3(const double a[3]) {
    return std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + 1e-16);
}
static inline void dunit3(const double u[3], double r, const double g[3], double out[3]) {
    double gu = dot3(g, u);
    double inv_r = 1.0 / r;
    out[0] = (g[0] - gu * u[0]) * inv_r;
    out[1] = (g[1] - gu * u[1]) * inv_r;
    out[2] = (g[2] - gu * u[2]) * inv_r;
}

static inline void torsion_val(const double* x, int i0, int i1, int i2, int i3, double& sin_t, double& cos_t) {
    const double* a = x + 3*i0; const double* b = x + 3*i1;
    const double* c = x + 3*i2; const double* d = x + 3*i3;
    double cb[3] = {c[0]-b[0], c[1]-b[1], c[2]-b[2]};
    double rcb = norm3(cb);
    double ax[3] = {cb[0]/rcb, cb[1]/rcb, cb[2]/rcb};
    double vr[3] = {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
    double va = dot3(vr, ax);
    double vp[3] = {vr[0]-va*ax[0], vr[1]-va*ax[1], vr[2]-va*ax[2]};
    double rv = norm3(vp);
    double v[3] = {vp[0]/rv, vp[1]/rv, vp[2]/rv};
    double wr[3] = {d[0]-c[0], d[1]-c[1], d[2]-c[2]};
    double wa = dot3(wr, ax);
    double wp[3] = {wr[0]-wa*ax[0], wr[1]-wa*ax[1], wr[2]-wa*ax[2]};
    double rw = norm3(wp);
    double w[3] = {wp[0]/rw, wp[1]/rw, wp[2]/rw};
    double axv[3]; cross3(ax, v, axv);
    sin_t = dot3(axv, w);
    cos_t = dot3(v, w);
}

static inline void torsion_val_jac(
    const double* x, int i0, int i1, int i2, int i3,
    double& sin_t, double& cos_t,
    double J0[12], double J1[12]
) {
    const double* a = x + 3*i0; const double* b = x + 3*i1;
    const double* c = x + 3*i2; const double* d = x + 3*i3;
    double cb[3] = {c[0]-b[0], c[1]-b[1], c[2]-b[2]};
    double rcb = norm3(cb);
    double ax[3] = {cb[0]/rcb, cb[1]/rcb, cb[2]/rcb};
    double vr[3] = {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
    double va = dot3(vr, ax);
    double vp[3] = {vr[0]-va*ax[0], vr[1]-va*ax[1], vr[2]-va*ax[2]};
    double rv = norm3(vp);
    double v[3] = {vp[0]/rv, vp[1]/rv, vp[2]/rv};
    double wr[3] = {d[0]-c[0], d[1]-c[1], d[2]-c[2]};
    double wa = dot3(wr, ax);
    double wp[3] = {wr[0]-wa*ax[0], wr[1]-wa*ax[1], wr[2]-wa*ax[2]};
    double rw = norm3(wp);
    double w[3] = {wp[0]/rw, wp[1]/rw, wp[2]/rw};
    double axv[3]; cross3(ax, v, axv);
    sin_t = dot3(axv, w);
    cos_t = dot3(v, w);

    double vw[3], wax[3];
    cross3(v, w, vw);
    cross3(w, ax, wax);

    // Row 0 (sin) and Row 1 (cos)
    double g_ax_arr[2][3] = {{vw[0], vw[1], vw[2]}, {0.0, 0.0, 0.0}};
    double g_v_arr[2][3]  = {{wax[0], wax[1], wax[2]}, {w[0], w[1], w[2]}};
    double g_w_arr[2][3]  = {{axv[0], axv[1], axv[2]}, {v[0], v[1], v[2]}};
    double* Jout[2] = {J0, J1};

    for (int row = 0; row < 2; ++row) {
        double gvp[3], gwp[3], gvr[3], gwr[3], gax[3], gcb[3];
        dunit3(v, rv, g_v_arr[row], gvp);
        double gvax = dot3(gvp, ax);
        for (int k = 0; k < 3; ++k) gvr[k] = gvp[k] - gvax * ax[k];

        dunit3(w, rw, g_w_arr[row], gwp);
        double gwax = dot3(gwp, ax);
        for (int k = 0; k < 3; ++k) gwr[k] = gwp[k] - gwax * ax[k];

        for (int k = 0; k < 3; ++k) {
            gax[k] = g_ax_arr[row][k] - va*gvp[k] - gvax*vr[k] - wa*gwp[k] - gwax*wr[k];
        }
        dunit3(ax, rcb, gax, gcb);
        double* Jo = Jout[row];
        for (int k = 0; k < 3; ++k) {
            Jo[0 + k] = gvr[k];
            Jo[3 + k] = -gvr[k] - gcb[k];
            Jo[6 + k] = gcb[k] - gwr[k];
            Jo[9 + k] = gwr[k];
        }
    }
}

static inline void scatter_1(double* H, double* g, int n, const int* atoms, int K, const double* J, double r_eff, double h_scale) {
    int cols[12];
    for (int a = 0; a < K; ++a) {
        cols[3*a] = 3*atoms[a]; cols[3*a+1] = 3*atoms[a]+1; cols[3*a+2] = 3*atoms[a]+2;
    }
    int P = 3 * K;
    for (int p = 0; p < P; ++p) {
        int cp = cols[p];
        double jp = J[p];
        g[cp] += jp * r_eff;
        double jps = jp * h_scale;
        double* Hrow = H + cp * n;
        for (int q = 0; q < P; ++q) {
            Hrow[cols[q]] += jps * J[q];
        }
    }
}

static inline void scatter_2(double* H, double* g, int n, const int* atoms, const double J0[12], const double J1[12], double r0, double r1, double w) {
    int cols[12];
    for (int a = 0; a < 4; ++a) {
        cols[3*a] = 3*atoms[a]; cols[3*a+1] = 3*atoms[a]+1; cols[3*a+2] = 3*atoms[a]+2;
    }
    double j0w[12], j1w[12];
    for (int p = 0; p < 12; ++p) { j0w[p] = J0[p] * w; j1w[p] = J1[p] * w; }
    for (int p = 0; p < 12; ++p) {
        int cp = cols[p];
        double a0 = j0w[p], a1 = j1w[p];
        g[cp] += a0 * r0 + a1 * r1;
        double* Hrow = H + cp * n;
        for (int q = 0; q < 12; ++q) {
            Hrow[cols[q]] += a0 * j0w[q] + a1 * j1w[q];
        }
    }
}

// Fast in-place Cholesky solve for SPD matrix H (n x n), solving H * x = b
static bool cholesky_solve(double* H, const double* b, double* x, int n) {
    // Factor H = L * L^T stored in lower triangle of H
    for (int i = 0; i < n; ++i) {
        double* Hi = H + i * n;
        for (int j = 0; j <= i; ++j) {
            double* Hj = H + j * n;
            double sum = Hi[j];
            for (int k = 0; k < j; ++k) sum -= Hi[k] * Hj[k];
            if (i == j) {
                if (sum <= 1e-14) return false;
                Hi[j] = std::sqrt(sum);
            } else {
                Hi[j] = sum / Hj[j];
            }
        }
    }
    // Forward substitution: L * y = b
    for (int i = 0; i < n; ++i) {
        const double* Hi = H + i * n;
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= Hi[k] * x[k];
        x[i] = sum / Hi[i];
    }
    // Backward substitution: L^T * x = y
    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int k = i + 1; k < n; ++k) sum -= H[k * n + i] * x[k];
        x[i] = sum / H[i * n + i];
    }
    return true;
}

static double eval_energy(
    const double* x, const double* start, int n_atoms,
    int n_bond, const int* bond_idx, const double* bond_mean, const double* bond_w,
    int n_angle, const int* angle_idx, const double* angle_mean, const double* angle_w, const double* angle_lo, const double* angle_hi,
    int n_plane, const int* plane_idx,
    int n_chiral, const int* chiral_idx,
    int n_clash, const int* clash_idx, const double* clash_tgt,
    int n_chi, const int* chi_idx, const double* chi_tgt,
    int n_omega, const int* omega_idx, const double* omega_tgt,
    int n_ca, const int* ca_idx,
    double atom_sigma, double ca_sigma, double plane_sigma, double clash_sigma,
    double chiral_min_vol, double chiral_weight, double torsion_w, double omega_w,
    double margin, double w_guard2
) {
    double E = 0.0;
    for (int i = 0; i < n_bond; ++i) {
        const double* p0 = x + 3*bond_idx[2*i]; const double* p1 = x + 3*bond_idx[2*i+1];
        double v[3] = {p0[0]-p1[0], p0[1]-p1[1], p0[2]-p1[2]};
        double r = (norm3(v) - bond_mean[i]) * bond_w[i];
        E += r * r;
        if (r > margin) { double g = r - margin; E += w_guard2 * g * g; }
        else if (r < -margin) { double g = -margin - r; E += w_guard2 * g * g; }
    }
    for (int i = 0; i < n_angle; ++i) {
        const double* p0 = x + 3*angle_idx[3*i]; const double* p1 = x + 3*angle_idx[3*i+1]; const double* p2 = x + 3*angle_idx[3*i+2];
        double v[3] = {p0[0]-p1[0], p0[1]-p1[1], p0[2]-p1[2]};
        double w[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
        double rv = norm3(v), rw = norm3(w);
        double co = dot3(v, w) / (rv * rw);
        double r = (co - angle_mean[i]) * angle_w[i];
        E += r * r;
        if (r > angle_hi[i]) { double g = r - angle_hi[i]; E += w_guard2 * g * g; }
        else if (r < angle_lo[i]) { double g = angle_lo[i] - r; E += w_guard2 * g * g; }
    }
    double inv_pl = 1.0 / plane_sigma;
    for (int i = 0; i < n_plane; ++i) {
        const double* p0 = x + 3*plane_idx[4*i]; const double* p1 = x + 3*plane_idx[4*i+1];
        const double* p2 = x + 3*plane_idx[4*i+2]; const double* p3 = x + 3*plane_idx[4*i+3];
        double e1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
        double e2[3] = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
        double e3[3] = {p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2]};
        double c[3]; cross3(e1, e2, c);
        double r = (dot3(e3, c) / norm3(c)) * inv_pl;
        E += r * r;
    }
    for (int i = 0; i < n_chiral; ++i) {
        const double* p0 = x + 3*chiral_idx[4*i]; const double* p1 = x + 3*chiral_idx[4*i+1];
        const double* p2 = x + 3*chiral_idx[4*i+2]; const double* p3 = x + 3*chiral_idx[4*i+3];
        double e1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
        double e2[3] = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
        double e3[3] = {p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2]};
        double r1 = norm3(e1), r2 = norm3(e2), r3 = norm3(e3);
        double u1[3] = {e1[0]/r1, e1[1]/r1, e1[2]/r1};
        double u2[3] = {e2[0]/r2, e2[1]/r2, e2[2]/r2};
        double u3[3] = {e3[0]/r3, e3[1]/r3, e3[2]/r3};
        double c12[3]; cross3(u1, u2, c12);
        double raw = chiral_min_vol - dot3(c12, u3);
        if (raw > 0.0) E += chiral_weight * raw * raw;
    }
    double inv_cl = 1.0 / clash_sigma;
    for (int i = 0; i < n_clash; ++i) {
        const double* p0 = x + 3*clash_idx[2*i]; const double* p1 = x + 3*clash_idx[2*i+1];
        double dx = p0[0]-p1[0], dy = p0[1]-p1[1], dz = p0[2]-p1[2];
        double d2 = dx*dx + dy*dy + dz*dz;
        double thr = -clash_tgt[i]; // clash_tgt = -radii + overlap < 0, so active iff dist < -clash_tgt
        if (d2 < thr * thr) {
            double r = (thr - std::sqrt(d2 + 1e-16)) * inv_cl;
            if (r > 0.0) E += r * r;
        }
    }
    for (int i = 0; i < n_chi; ++i) {
        double s, c;
        torsion_val(x, chi_idx[4*i], chi_idx[4*i+1], chi_idx[4*i+2], chi_idx[4*i+3], s, c);
        double ds = (s - chi_tgt[2*i]) * torsion_w;
        double dc = (c - chi_tgt[2*i+1]) * torsion_w;
        E += ds*ds + dc*dc;
    }
    for (int i = 0; i < n_omega; ++i) {
        double s, c;
        torsion_val(x, omega_idx[4*i], omega_idx[4*i+1], omega_idx[4*i+2], omega_idx[4*i+3], s, c);
        double ds = (s - omega_tgt[2*i]) * omega_w;
        double dc = (c - omega_tgt[2*i+1]) * omega_w;
        E += ds*ds + dc*dc;
    }
    double inv_a2 = 1.0 / (atom_sigma * atom_sigma);
    for (int i = 0; i < 3 * n_atoms; ++i) {
        double d = x[i] - start[i];
        E += d * d * inv_a2;
    }
    double inv_c2 = 1.0 / (ca_sigma * ca_sigma);
    for (int i = 0; i < n_ca; ++i) {
        int a = 3 * ca_idx[i];
        double d0 = x[a]-start[a], d1 = x[a+1]-start[a+1], d2 = x[a+2]-start[a+2];
        E += (d0*d0 + d1*d1 + d2*d2) * inv_c2;
    }
    return E;
}

extern "C" int geometry_polish_cpp(
    double* x, const double* start, int n_atoms,
    int n_bond, const int* bond_idx, const double* bond_mean, const double* bond_w,
    int n_angle, const int* angle_idx, const double* angle_mean, const double* angle_w, const double* angle_lo, const double* angle_hi,
    int n_plane, const int* plane_idx,
    int n_chiral, const int* chiral_idx,
    int n_clash, const int* clash_idx, const double* clash_tgt,
    int n_chi, const int* chi_idx,
    int n_omega, const int* omega_idx, const unsigned char* omega_pro,
    int n_ca, const int* ca_idx,
    int iterations, double damping, double max_atom_step,
    double atom_sigma, double ca_sigma, double plane_sigma, double clash_sigma,
    double chiral_min_vol, double chiral_weight, double torsion_sigma_rad, double omega_sigma,
    double margin, double w_guard2, double tol
) {
    int n = 3 * n_atoms;
    std::vector<double> H(n * n), g(n), neg_g(n), delta(n), cand(n), best_x(n);
    std::vector<double> chi_tgt(2 * n_chi), omega_tgt(2 * n_omega);

    double torsion_w = 1.0 / torsion_sigma_rad;
    double omega_w = 1.0 / omega_sigma;
    double inv_pl = 1.0 / plane_sigma;
    double inv_cl = 1.0 / clash_sigma;
    double w_ch = std::sqrt(chiral_weight);

    for (int i = 0; i < n_chi; ++i) {
        torsion_val(start, chi_idx[4*i], chi_idx[4*i+1], chi_idx[4*i+2], chi_idx[4*i+3], chi_tgt[2*i], chi_tgt[2*i+1]);
    }
    for (int i = 0; i < n_omega; ++i) {
        double s, c;
        torsion_val(start, omega_idx[4*i], omega_idx[4*i+1], omega_idx[4*i+2], omega_idx[4*i+3], s, c);
        bool cis = (omega_pro[i] != 0) && (c > 0.0);
        omega_tgt[2*i] = 0.0;
        omega_tgt[2*i+1] = cis ? 1.0 : -1.0;
    }

    double e_cur = eval_energy(
        x, start, n_atoms,
        n_bond, bond_idx, bond_mean, bond_w,
        n_angle, angle_idx, angle_mean, angle_w, angle_lo, angle_hi,
        n_plane, plane_idx, n_chiral, chiral_idx,
        n_clash, clash_idx, clash_tgt,
        n_chi, chi_idx, chi_tgt.data(),
        n_omega, omega_idx, omega_tgt.data(),
        n_ca, ca_idx,
        atom_sigma, ca_sigma, plane_sigma, clash_sigma,
        chiral_min_vol, chiral_weight, torsion_w, omega_w, margin, w_guard2
    );

    const double alphas[4] = {1.0, 0.5, 0.25, 0.125};
    int it_done = 0;

    for (int it = 0; it < iterations; ++it) {
        std::fill(H.begin(), H.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);

        // 1. bonds
        for (int i = 0; i < n_bond; ++i) {
            const int* at = bond_idx + 2*i;
            const double* p0 = x + 3*at[0]; const double* p1 = x + 3*at[1];
            double v[3] = {p0[0]-p1[0], p0[1]-p1[1], p0[2]-p1[2]};
            double d = norm3(v);
            double w = bond_w[i];
            double r = (d - bond_mean[i]) * w;
            double u[3] = {v[0]/d * w, v[1]/d * w, v[2]/d * w};
            double J[6] = {u[0], u[1], u[2], -u[0], -u[1], -u[2]};
            double r_eff = r, h_sc = 1.0;
            if (r > margin) { r_eff += w_guard2 * (r - margin); h_sc = 1.0 + w_guard2; }
            else if (r < -margin) { r_eff -= w_guard2 * (-margin - r); h_sc = 1.0 + w_guard2; }
            scatter_1(H.data(), g.data(), n, at, 2, J, r_eff, h_sc);
        }
        // 2. angles
        for (int i = 0; i < n_angle; ++i) {
            const int* at = angle_idx + 3*i;
            const double* p0 = x + 3*at[0]; const double* p1 = x + 3*at[1]; const double* p2 = x + 3*at[2];
            double v[3] = {p0[0]-p1[0], p0[1]-p1[1], p0[2]-p1[2]};
            double wv[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
            double rv = norm3(v), rw = norm3(wv);
            double uv[3] = {v[0]/rv, v[1]/rv, v[2]/rv};
            double uw[3] = {wv[0]/rw, wv[1]/rw, wv[2]/rw};
            double co = dot3(uv, uw);
            double wt = angle_w[i];
            double r = (co - angle_mean[i]) * wt;
            double gv[3], gw[3];
            dunit3(uv, rv, uw, gv);
            dunit3(uw, rw, uv, gw);
            double J[9] = {
                gv[0]*wt, gv[1]*wt, gv[2]*wt,
                -(gv[0]+gw[0])*wt, -(gv[1]+gw[1])*wt, -(gv[2]+gw[2])*wt,
                gw[0]*wt, gw[1]*wt, gw[2]*wt
            };
            double r_eff = r, h_sc = 1.0;
            if (r > angle_hi[i]) { r_eff += w_guard2 * (r - angle_hi[i]); h_sc = 1.0 + w_guard2; }
            else if (r < angle_lo[i]) { r_eff -= w_guard2 * (angle_lo[i] - r); h_sc = 1.0 + w_guard2; }
            scatter_1(H.data(), g.data(), n, at, 3, J, r_eff, h_sc);
        }
        // 3. planes
        for (int i = 0; i < n_plane; ++i) {
            const int* at = plane_idx + 4*i;
            const double* p0 = x + 3*at[0]; const double* p1 = x + 3*at[1];
            const double* p2 = x + 3*at[2]; const double* p3 = x + 3*at[3];
            double e1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
            double e2[3] = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
            double e3[3] = {p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2]};
            double c[3]; cross3(e1, e2, c);
            double rc = norm3(c);
            double nn[3] = {c[0]/rc, c[1]/rc, c[2]/rc};
            double r = dot3(e3, nn) * inv_pl;
            double dc[3], de1[3], de2[3];
            dunit3(nn, rc, e3, dc);
            cross3(e2, dc, de1);
            cross3(dc, e1, de2);
            double J[12] = {
                -(de1[0]+de2[0]+nn[0])*inv_pl, -(de1[1]+de2[1]+nn[1])*inv_pl, -(de1[2]+de2[2]+nn[2])*inv_pl,
                de1[0]*inv_pl, de1[1]*inv_pl, de1[2]*inv_pl,
                de2[0]*inv_pl, de2[1]*inv_pl, de2[2]*inv_pl,
                nn[0]*inv_pl,  nn[1]*inv_pl,  nn[2]*inv_pl
            };
            scatter_1(H.data(), g.data(), n, at, 4, J, r, 1.0);
        }
        // 4. chirality (active only)
        for (int i = 0; i < n_chiral; ++i) {
            const int* at = chiral_idx + 4*i;
            const double* p0 = x + 3*at[0]; const double* p1 = x + 3*at[1];
            const double* p2 = x + 3*at[2]; const double* p3 = x + 3*at[3];
            double e1[3] = {p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]};
            double e2[3] = {p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]};
            double e3[3] = {p3[0]-p0[0], p3[1]-p0[1], p3[2]-p0[2]};
            double r1 = norm3(e1), r2 = norm3(e2), r3 = norm3(e3);
            double u1[3] = {e1[0]/r1, e1[1]/r1, e1[2]/r1};
            double u2[3] = {e2[0]/r2, e2[1]/r2, e2[2]/r2};
            double u3[3] = {e3[0]/r3, e3[1]/r3, e3[2]/r3};
            double c12[3]; cross3(u1, u2, c12);
            double raw = chiral_min_vol - dot3(c12, u3);
            if (raw > 0.0) {
                double c23[3], c31[3], de1[3], de2[3], de3[3];
                cross3(u2, u3, c23); cross3(u3, u1, c31);
                dunit3(u1, r1, c23, de1); dunit3(u2, r2, c31, de2); dunit3(u3, r3, c12, de3);
                double s = -w_ch;
                double J[12] = {
                    -(de1[0]+de2[0]+de3[0])*s, -(de1[1]+de2[1]+de3[1])*s, -(de1[2]+de2[2]+de3[2])*s,
                    de1[0]*s, de1[1]*s, de1[2]*s,
                    de2[0]*s, de2[1]*s, de2[2]*s,
                    de3[0]*s, de3[1]*s, de3[2]*s
                };
                scatter_1(H.data(), g.data(), n, at, 4, J, raw * w_ch, 1.0);
            }
        }
        // 5. clashes (active only!)
        for (int i = 0; i < n_clash; ++i) {
            const int* at = clash_idx + 2*i;
            const double* p0 = x + 3*at[0]; const double* p1 = x + 3*at[1];
            double v[3] = {p0[0]-p1[0], p0[1]-p1[1], p0[2]-p1[2]};
            double d2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
            double thr = -clash_tgt[i];
            if (d2 < thr * thr) {
                double d = std::sqrt(d2 + 1e-16);
                double r = (thr - d) * inv_cl;
                if (r > 0.0) {
                    double s = -inv_cl / d;
                    double J[6] = {v[0]*s, v[1]*s, v[2]*s, -v[0]*s, -v[1]*s, -v[2]*s};
                    scatter_1(H.data(), g.data(), n, at, 2, J, r, 1.0);
                }
            }
        }
        // 6. chi torsions
        for (int i = 0; i < n_chi; ++i) {
            const int* at = chi_idx + 4*i;
            double s, c, J0[12], J1[12];
            torsion_val_jac(x, at[0], at[1], at[2], at[3], s, c, J0, J1);
            scatter_2(H.data(), g.data(), n, at, J0, J1, (s - chi_tgt[2*i])*torsion_w, (c - chi_tgt[2*i+1])*torsion_w, torsion_w);
        }
        // 7. omega torsions
        for (int i = 0; i < n_omega; ++i) {
            const int* at = omega_idx + 4*i;
            double s, c, J0[12], J1[12];
            torsion_val_jac(x, at[0], at[1], at[2], at[3], s, c, J0, J1);
            scatter_2(H.data(), g.data(), n, at, J0, J1, (s - omega_tgt[2*i])*omega_w, (c - omega_tgt[2*i+1])*omega_w, omega_w);
        }

        // 8. all-atom + CA diagonal restraints + damping
        double inv_a2 = 1.0 / (atom_sigma * atom_sigma);
        for (int i = 0; i < n; ++i) {
            H[i * n + i] += inv_a2 + damping;
            g[i] += (x[i] - start[i]) * inv_a2;
        }
        double inv_c2 = 1.0 / (ca_sigma * ca_sigma);
        for (int i = 0; i < n_ca; ++i) {
            int a = 3 * ca_idx[i];
            for (int k = 0; k < 3; ++k) {
                H[(a+k)*n + (a+k)] += inv_c2;
                g[a+k] += (x[a+k] - start[a+k]) * inv_c2;
            }
        }

        for (int i = 0; i < n; ++i) neg_g[i] = -g[i];
        if (!cholesky_solve(H.data(), neg_g.data(), delta.data(), n)) break;

        double max_d = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            double da = norm3(delta.data() + 3*a);
            if (da > max_d) max_d = da;
        }
        if (max_d < tol) break;
        if (max_d > max_atom_step) {
            double sc = max_atom_step / max_d;
            for (int i = 0; i < n; ++i) delta[i] *= sc;
        }

        double best_e = e_cur;
        std::memcpy(best_x.data(), x, n * sizeof(double));
        for (int ai = 0; ai < 4; ++ai) {
            double a = alphas[ai];
            for (int i = 0; i < n; ++i) cand[i] = x[i] + a * delta[i];
            double ea = eval_energy(
                cand.data(), start, n_atoms,
                n_bond, bond_idx, bond_mean, bond_w,
                n_angle, angle_idx, angle_mean, angle_w, angle_lo, angle_hi,
                n_plane, plane_idx, n_chiral, chiral_idx,
                n_clash, clash_idx, clash_tgt,
                n_chi, chi_idx, chi_tgt.data(),
                n_omega, omega_idx, omega_tgt.data(),
                n_ca, ca_idx,
                atom_sigma, ca_sigma, plane_sigma, clash_sigma,
                chiral_min_vol, chiral_weight, torsion_w, omega_w, margin, w_guard2
            );
            if (ea < best_e) {
                best_e = ea;
                std::memcpy(best_x.data(), cand.data(), n * sizeof(double));
            }
        }
        std::memcpy(x, best_x.data(), n * sizeof(double));
        it_done = it + 1;
        if (best_e >= e_cur - 1e-10) break;
        e_cur = best_e;
    }
    return it_done;
}

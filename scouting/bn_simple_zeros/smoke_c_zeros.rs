// Multi-threaded Rust critical-line Riemann zeta zero, derivative & Lehmer-extremum finder.
// Usage: smoke_c_zeros <T_start> <target_n_zeros>
// Outputs binary f64 records of 5 floats per zero:
//   (gamma_n, abs_Z_prime_n, t_star_next, Z_star_next, Z_dd_star_next)
// plus prints integrity diagnostics (Turing expected count vs found count) to stderr.
use std::env;
use std::f64::consts::PI;
use std::io::{self, Write};
use std::thread;

#[inline]
fn hardy_theta(t: f64) -> f64 {
    let half_t = 0.5 * t;
    let inv_t = 1.0 / t;
    let inv_t2 = inv_t * inv_t;
    half_t * (t / (2.0 * PI)).ln() - half_t - PI / 8.0
        + inv_t / 48.0
        + 7.0 * inv_t * inv_t2 / 5760.0
}

#[inline]
fn sinc_pi(x: f64) -> f64 {
    let px = PI * x;
    if px.abs() < 1e-6 {
        1.0 - px * px / 6.0 + px.powi(4) / 120.0
    } else {
        px.sin() / px
    }
}

#[inline]
fn rs_c0(p: f64) -> f64 {
    if (p - 0.25).abs() < 1e-3 {
        let eps = p - 0.25;
        0.5 * (1.0 - 2.0 * eps) * sinc_pi(eps * (1.0 - 2.0 * eps)) / sinc_pi(2.0 * eps)
    } else if (p - 0.75).abs() < 1e-3 {
        let eps = p - 0.75;
        0.5 * (1.0 + 2.0 * eps) * sinc_pi(eps * (1.0 + 2.0 * eps)) / sinc_pi(2.0 * eps)
    } else {
        (2.0 * PI * (p * p - p - 0.0625)).cos() / (2.0 * PI * p).cos()
    }
}

fn hardy_z(t: f64) -> f64 {
    let x = (t / (2.0 * PI)).sqrt();
    let m = x.floor() as usize;
    let p = x - (m as f64);
    let theta = hardy_theta(t);

    let mut sum = 0.0f64;
    for n in 1..=m {
        let nf = n as f64;
        sum += (theta - t * nf.ln()).cos() / nf.sqrt();
    }
    let sign = if (m - 1) % 2 == 0 { 1.0 } else { -1.0 };
    2.0 * sum + sign * x.powf(-0.5) * rs_c0(p)
}

fn bisect_root(mut a: f64, mut b: f64, mut fa: f64, mut fb: f64) -> f64 {
    for _ in 0..52 {
        let mid = 0.5 * (a + b);
        if (b - a).abs() < 1e-12 {
            return mid;
        }
        let fm = hardy_z(mid);
        if fm == 0.0 {
            return mid;
        }
        if (fa > 0.0 && fm < 0.0) || (fa < 0.0 && fm > 0.0) {
            b = mid;
            fb = fm;
        } else {
            a = mid;
            fa = fm;
        }
        let _ = fb;
    }
    0.5 * (a + b)
}

fn golden_min<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, f: F) -> (f64, f64) {
    let gr = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..46 {
        if (b - a).abs() < 1e-11 {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        }
    }
    let x = 0.5 * (a + b);
    (x, f(x))
}

fn find_zeros_in_chunk(t_a: f64, t_b: f64, dt: f64) -> Vec<f64> {
    let n_steps = ((t_b - t_a) / dt).ceil() as usize;
    let step = (t_b - t_a) / (n_steps as f64);
    let mut ts = Vec::with_capacity(n_steps + 1);
    let mut zs = Vec::with_capacity(n_steps + 1);
    for i in 0..=n_steps {
        let t = t_a + (i as f64) * step;
        ts.push(t);
        zs.push(hardy_z(t));
    }

    let mut roots = Vec::new();
    for i in 0..n_steps {
        let z0 = zs[i];
        let z1 = zs[i + 1];
        if (z0 > 0.0 && z1 <= 0.0) || (z0 < 0.0 && z1 >= 0.0) || z0 == 0.0 {
            if z0 == 0.0 {
                roots.push(ts[i]);
            } else if z1 != 0.0 {
                roots.push(bisect_root(ts[i], ts[i + 1], z0, z1));
            }
        } else if i > 0 && i + 1 <= n_steps && zs[i - 1] * z0 > 0.0 {
            // Sub-grid Lehmer pair detector: ONLY when all three (i-1, i, i+1) have the SAME sign!
            let za = zs[i - 1].abs();
            let zb = zs[i].abs();
            let zc = zs[i + 1].abs();
            if zb < za && zb < zc && zb < 0.35 {
                let sgn = zs[i].signum();
                let (t_ext, signed_min) = golden_min(ts[i - 1], ts[i + 1], |t| sgn * hardy_z(t));
                if signed_min < 0.0 {
                    // Found a tight sub-grid Lehmer pair! Bisect both roots cleanly.
                    let z_ext = sgn * signed_min;
                    let r1 = bisect_root(ts[i - 1], t_ext, zs[i - 1], z_ext);
                    let r2 = bisect_root(t_ext, ts[i + 1], z_ext, zs[i + 1]);
                    roots.push(r1);
                    roots.push(r2);
                }
            }
        }
    }
    roots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Deduplicate roots closer than 1e-9 (from overlapping Lehmer window boundaries)
    let mut dedup: Vec<f64> = Vec::with_capacity(roots.len());
    for r in roots {
        if r >= t_a && r < t_b {
            if dedup.last().map_or(true, |prev| (r - *prev).abs() > 1e-9) {
                dedup.push(r);
            }
        }
    }
    dedup
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let t_start: f64 = args[1].parse().unwrap();
    let target_zeros: usize = args[2].parse().unwrap();

    let mean_gap = 2.0 * PI / (t_start / (2.0 * PI)).ln();
    let span = (target_zeros as f64) * mean_gap * 1.04;
    let t_end = t_start + span;
    let dt = mean_gap / 22.0;

    let n_threads = 12usize;
    let chunk_span = span / (n_threads as f64);

    let mut handles = Vec::new();
    for th in 0..n_threads {
        let ca = t_start + (th as f64) * chunk_span;
        let cb = if th + 1 == n_threads { t_end } else { ca + chunk_span };
        // Add tiny overlap pad of 2*dt on interior search for Lehmer detector, clipped to [ca, cb)
        handles.push(thread::spawn(move || find_zeros_in_chunk(ca, cb, dt)));
    }

    let mut all_zeros = Vec::new();
    for h in handles {
        all_zeros.extend(h.join().unwrap());
    }
    all_zeros.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut zeros: Vec<f64> = Vec::with_capacity(all_zeros.len());
    for r in all_zeros {
        if zeros.last().map_or(true, |p| (r - *p).abs() > 1e-9) {
            zeros.push(r);
        }
    }
    if zeros.len() > target_zeros + 1 {
        zeros.truncate(target_zeros + 1);
    }

    let t_first = zeros[0];
    let t_last = *zeros.last().unwrap();
    // Smooth Riemann-von Mangoldt expected count between first and last zero
    let expected_gaps = (hardy_theta(t_last) - hardy_theta(t_first)) / PI;
    let actual_gaps = (zeros.len() - 1) as f64;
    eprintln!(
        "[T={:.1e}] Found {} zeros (gaps={}, RvM_expected={:.2}, diff={:+.2})",
        t_start,
        zeros.len(),
        zeros.len() - 1,
        expected_gaps,
        actual_gaps - expected_gaps
    );

    // Parallel computation of |Z'(gamma_n)| and inter-zero Lehmer extremum (t_*, Z(t_*), Z''(t_*))
    let n_out = zeros.len() - 1;
    let chunk_z = (n_out + n_threads - 1) / n_threads;
    let zeros_arc = std::sync::Arc::new(zeros);

    let mut rec_handles = Vec::new();
    for th in 0..n_threads {
        let s_idx = th * chunk_z;
        let e_idx = ((th + 1) * chunk_z).min(n_out);
        if s_idx >= e_idx {
            continue;
        }
        let z_ref = std::sync::Arc::clone(&zeros_arc);
        rec_handles.push(thread::spawn(move || {
            let mut buf = Vec::with_capacity((e_idx - s_idx) * 5);
            let h_fd = 1e-5f64;
            for i in s_idx..e_idx {
                let g0 = z_ref[i];
                let g1 = z_ref[i + 1];
                // 4th-order central difference for Z'(g0)
                let zp = (-hardy_z(g0 + 2.0 * h_fd) + 8.0 * hardy_z(g0 + h_fd)
                    - 8.0 * hardy_z(g0 - h_fd) + hardy_z(g0 - 2.0 * h_fd))
                    / (12.0 * h_fd);
                // Find extremum of |Z(t)| inside (g0, g1)
                let mid = 0.5 * (g0 + g1);
                let sgn = hardy_z(mid).signum();
                let (t_star, neg_abs) = golden_min(g0, g1, |t| -sgn * hardy_z(t));
                let z_star = -sgn * neg_abs;
                let h2 = ((g1 - g0) * 0.02).min(1e-4).max(1e-6);
                let z_dd = (hardy_z(t_star + h2) - 2.0 * z_star + hardy_z(t_star - h2)) / (h2 * h2);

                buf.push(g0);
                buf.push(zp.abs());
                buf.push(t_star);
                buf.push(z_star);
                buf.push(z_dd);
            }
            buf
        }));
    }

    let mut out_bytes = Vec::with_capacity(n_out * 5 * 8);
    for h in rec_handles {
        for v in h.join().unwrap() {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    io::stdout().write_all(&out_bytes).unwrap();
}

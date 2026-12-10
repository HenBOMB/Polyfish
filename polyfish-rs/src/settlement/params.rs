//! Calibration constants for settlement inference.

/// Marginal village density on legal tiles in Legacy Tiny Drylands.
pub const P_BASE: f32 = 0.1664;

/// Calibrated ratio of per-tile resource rates in the inner and outer rings.
pub const RESOURCE_INNER_OUTER_RATIO: f32 = 2.689;

/// P(a tile carries SEAT 2's climate) by seat-ordered `d(t, cap1) - d(t, cap2)`,
/// index 0 = delta −5. The generator grows climate regions in seat order,
/// giving seat 1 an advantage when both capitals are equally distant.
const CLIMATE_P_SEAT2: [f32; 11] = [
    0.0002, 0.0013, 0.0030, 0.0197, 0.0879, 0.0447, 0.9080, 0.9796, 0.9966, 0.9995, 1.0000,
];

/// Likelihoods are clamped away from {0,1}: climate is spatially correlated, so
/// one mis-modelled tile must never be able to eliminate the true capital.
pub(super) const LIKELIHOOD_FLOOR: f32 = 1e-3;

/// How many INDEPENDENT observations the whole climate field is worth. The
/// per-tile likelihoods are Voronoi-correlated, so C3 uses the MEAN
/// log-likelihood scaled by this. Set to 0.0 to use pure elimination.
pub const C3_EVIDENCE: f32 = 1.0;

/// Calibration override for [`C3_EVIDENCE`] (`POLYFISH_C3_EVIDENCE`), so the
/// weight can be swept without a rebuild. Unset in normal operation.
pub(super) fn c3_evidence() -> f32 {
    static CACHED: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("POLYFISH_C3_EVIDENCE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(C3_EVIDENCE)
    })
}

/// IPF sweeps used to reconcile the existence constraints. Supports are ≤25
/// tiles and overlap shallowly, so this converges well before it matters.
pub(super) const IPF_SWEEPS: usize = 3;

/// P(a tile carries seat 2's climate) for a seat-ordered distance difference.
pub(super) fn climate_p_seat2(delta: i32) -> f32 {
    let i = (delta + 5).clamp(0, (CLIMATE_P_SEAT2.len() - 1) as i32) as usize;
    CLIMATE_P_SEAT2[i]
}

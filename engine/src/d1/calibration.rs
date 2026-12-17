//! Temperature scaling and monotone probability calibration tables (`calibration.json`).

use std::collections::BTreeMap;

use serde::Deserialize;

/// Calibration metadata embedded in a D1 checkpoint's `calibration.json` (and
/// stored in MCF section `0x0108 AuxData` under `"calibration.json"`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Calibration {
    #[serde(default)]
    pub temperatures: BTreeMap<String, f64>,
    #[serde(default = "default_temp")]
    pub default: f64,
    #[serde(default)]
    pub tables: BTreeMap<String, Vec<[f64; 2]>>,
}

fn default_temp() -> f64 {
    1.0
}

impl Calibration {
    /// Parses a `calibration.json` payload.
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid calibration.json: {e}"))
    }

    /// Bucket key matching `LiquidAI/d1-2B/calibration.py:bucket`.
    pub fn bucket(kind: &str, cardinality: usize) -> String {
        match kind {
            "noul" => "noul".to_string(),
            "score" => format!("score:{cardinality}"),
            _ if cardinality <= 3 => "choice:small".to_string(),
            _ if cardinality <= 8 => "choice:mid".to_string(),
            _ if cardinality <= 26 => "choice:large".to_string(),
            _ => "choice:inventory".to_string(),
        }
    }

    /// Effective temperature for a question bucket.
    pub fn temperature(&self, kind: &str, cardinality: usize) -> f64 {
        let key = Self::bucket(kind, cardinality);
        let t = self.temperatures.get(&key).copied().unwrap_or(self.default);
        if t.is_finite() && t > 0.0 { t } else { 1.0 }
    }

    /// Scales option scores by `1 / temperature`.
    pub fn scale_scores(&self, kind: &str, cardinality: usize, scores: &[f64]) -> Vec<f64> {
        let t = self.temperature(kind, cardinality);
        if (t - 1.0).abs() < f64::EPSILON {
            scores.to_vec()
        } else {
            scores.iter().map(|&s| s / t).collect()
        }
    }

    /// Maps a raw probability through the named monotone knot table (`tables[name]`).
    pub fn through(&self, name: &str, value: f64) -> f64 {
        match self.tables.get(name) {
            Some(knots) if !knots.is_empty() => interp_knots(value, knots),
            _ => value,
        }
    }

    /// Reads a calibration table backwards: finds the quantile level whose
    /// observed share equals `share` (`Calibration.level`).
    pub fn level(&self, name: &str, share: f64) -> f64 {
        let Some(knots) = self.tables.get(name) else {
            return share;
        };
        if knots.is_empty() {
            return share;
        }
        let reversed: Vec<[f64; 2]> = knots.iter().map(|&[x, y]| [y, x]).collect();
        interp_knots(share, &reversed)
    }
}

/// Piecewise-linear interpolation over increasing `[raw, calibrated]` knots,
/// clamped flat past the ends (`calibration.py:through`).
fn interp_knots(value: f64, knots: &[[f64; 2]]) -> f64 {
    let idx = knots.partition_point(|pair| pair[0] < value);
    if idx == 0 {
        return knots[0][1];
    }
    if idx >= knots.len() {
        return knots[knots.len() - 1][1];
    }
    let [a, pa] = knots[idx - 1];
    let [b, pb] = knots[idx];
    if (b - a).abs() <= f64::EPSILON {
        pa
    } else {
        pa + (value - a) * (pb - pa) / (b - a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn through_and_level_interpolate_monotone_knots_and_clamp() {
        let cal = Calibration::from_json(
            br#"{
                "default": 1.3374,
                "temperatures": {"noul": 1.2},
                "tables": {
                    "found:text": [[0.1, 0.0], [0.5, 0.4], [0.9, 1.0]]
                }
            }"#,
        )
        .expect("parse");
        assert!((cal.temperature("noul", 2) - 1.2).abs() < 1e-12);
        assert!((cal.temperature("choice", 3) - 1.3374).abs() < 1e-12);
        assert_eq!(cal.through("found:text", 0.05), 0.0);
        assert_eq!(cal.through("found:text", 0.95), 1.0);
        assert!((cal.through("found:text", 0.3) - 0.2).abs() < 1e-12);
        assert!((cal.level("found:text", 0.2) - 0.3).abs() < 1e-12);
    }
}

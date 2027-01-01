use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Info,
}

/// Structured issue aligned with `haircraft.v3` / `mrelay.rsi.v2` for Agent self-repair.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiagnosticIssue {
    pub stage: String,
    pub object: String,
    pub code: String,
    pub severity: DiagnosticSeverity,
    pub count: usize,
    pub metric: f64,
    pub threshold: f64,
    pub fix_operator: String,
    pub fix_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct DiagnosticSummary {
    pub panel_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub seam_count: usize,
    pub max_penetration_mm: f64,
    pub max_seam_gap_mm: f64,
    pub max_strain_pct: f64,
    pub mean_stress_kpa: f64,
    pub layer_inversions: usize,
    pub contact_overflow_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiagnosticReport {
    pub schema_version: String,
    pub passed: bool,
    pub issues: Vec<DiagnosticIssue>,
    pub summary: DiagnosticSummary,
}

impl DiagnosticReport {
    pub fn new(summary: DiagnosticSummary, issues: Vec<DiagnosticIssue>) -> Self {
        let passed = !issues
            .iter()
            .any(|i| i.severity == DiagnosticSeverity::Error);
        Self {
            schema_version: "tailor.v2".to_string(),
            passed,
            issues,
            summary,
        }
    }
}

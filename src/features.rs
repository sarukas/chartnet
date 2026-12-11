//! Turns a column of raw cell values into the network's input vector.
//!
//! This part is ordinary code, not network: it parses cells and counts.
//! All thresholds and decisions live in the weights in `net.rs`.

use crate::net::N_IN;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Temporal,
    Numeric,
    Categorical,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Temporal => "temporal",
            Kind::Numeric => "numeric",
            Kind::Categorical => "categorical",
        }
    }

    pub fn parse(s: &str) -> Option<Kind> {
        match s {
            "temporal" => Some(Kind::Temporal),
            "numeric" => Some(Kind::Numeric),
            "categorical" => Some(Kind::Categorical),
            _ => None,
        }
    }
}

/// The shape of the x column: its kind, distinct values and row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub kind: Kind,
    pub distinct: usize,
    pub rows: usize,
}

impl Shape {
    /// Inputs in the order of `net::INPUTS`.
    pub fn inputs(&self) -> [f64; N_IN] {
        let flag = |k| if self.kind == k { 1.0 } else { 0.0 };
        [
            flag(Kind::Temporal),
            flag(Kind::Numeric),
            flag(Kind::Categorical),
            ((self.distinct.max(1) as f64).log2() / 10.0).min(1.0),
            self.distinct as f64 / self.rows.max(1) as f64,
        ]
    }

    /// Describes a column of cells. Empty cells are ignored.
    pub fn of_column<'a>(cells: impl IntoIterator<Item = &'a str>) -> Shape {
        let cells: Vec<&str> = cells.into_iter().map(str::trim).filter(|c| !c.is_empty()).collect();
        let numbers: Option<Vec<f64>> = cells.iter().map(|c| parse_number(c)).collect();
        let all_years = !cells.is_empty() && cells.iter().all(|c| is_year(c));
        let kind = if cells.is_empty() {
            Kind::Categorical
        } else if all_years || cells.iter().all(|c| is_temporal(c)) {
            Kind::Temporal
        } else if numbers.is_some() {
            Kind::Numeric
        } else {
            Kind::Categorical
        };
        let distinct = match (&numbers, kind) {
            // 1, 1.0 and 1e0 are one value.
            (Some(n), Kind::Numeric) => n.iter().map(|v| (v + 0.0).to_bits()).collect::<HashSet<_>>().len(),
            _ => cells.iter().collect::<HashSet<_>>().len(),
        };
        Shape { kind, distinct, rows: cells.len() }
    }
}

fn parse_number(s: &str) -> Option<f64> {
    let cleaned: String = s.chars().filter(|c| *c != ',' && *c != '_').collect();
    let cleaned = cleaned.trim_end_matches('%');
    cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn is_year(s: &str) -> bool {
    s.len() == 4 && s.parse::<u32>().is_ok_and(|y| (1900..=2100).contains(&y))
}

const MONTHS: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

fn is_month_name(s: &str) -> bool {
    let s = s.to_ascii_lowercase();
    const FULL: [&str; 12] = [
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december",
    ];
    MONTHS.contains(&s.as_str()) || FULL.contains(&s.as_str()) || s == "sept"
}

fn int_in(s: &str, lo: u32, hi: u32) -> bool {
    !s.is_empty() && s.len() <= 4 && s.bytes().all(|b| b.is_ascii_digit())
        && s.parse::<u32>().is_ok_and(|v| (lo..=hi).contains(&v))
}

fn is_quarter(s: &str) -> bool {
    matches!(s.as_bytes(), [b'Q' | b'q', b'1'..=b'4'])
}

/// Recognises common date and time spellings. A lone number is not a date
/// here; columns of plain years are handled by the caller.
fn is_temporal(s: &str) -> bool {
    // Split a trailing time off: "2024-01-05T10:00:00Z", "2024-01-05 10:00".
    let (date, time) = match s.find(|c| c == 'T' || c == ' ') {
        Some(i) if s[i + 1..].contains(':') => (&s[..i], Some(&s[i + 1..])),
        _ => (s, None),
    };
    if let Some(t) = time {
        let ok = t.len() >= 4
            && t.bytes().all(|b| b.is_ascii_digit() || b":.+-Z".contains(&b))
            && t.as_bytes()[0].is_ascii_digit();
        if !ok {
            return false;
        }
    }
    let parts: Vec<&str> = date.split(|c| "-/. ,".contains(c)).filter(|p| !p.is_empty()).collect();
    match parts.as_slice() {
        // 2024-03, 2024-Q1, Q1 2024, Mar 2024, 2024 Mar
        [a, b] => {
            (is_year(a) && (int_in(b, 1, 12) || is_quarter(b) || is_month_name(b)))
                || (is_year(b) && (is_quarter(a) || is_month_name(a)))
        }
        // 2024-03-05, 05/03/2024, 5 Mar 2024, Mar 5, 2024
        [a, b, c] => {
            (is_year(a) && int_in(b, 1, 12) && int_in(c, 1, 31))
                || (is_year(c) && int_in(a, 1, 31) && int_in(b, 1, 31))
                || (is_year(c) && int_in(a, 1, 31) && is_month_name(b))
                || (is_year(c) && is_month_name(a) && int_in(b, 1, 31))
        }
        // Jan, February
        [a] => time.is_none() && is_month_name(a),
        _ => false,
    }
}

/// Minimal CSV reader: comma separated, double quotes, `""` escapes.
pub fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                cell.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => row.push(std::mem::take(&mut cell)),
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !quoted => {}
            c => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows.retain(|r| r.iter().any(|c| !c.trim().is_empty()));
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(cells: &[&str]) -> Kind {
        Shape::of_column(cells.iter().copied()).kind
    }

    #[test]
    fn recognises_dates() {
        for s in [
            "2024-03-05", "2024/03/05", "05.03.2024", "3/5/2024", "2024-03", "2024-Q1", "Q3 2024",
            "Mar 2024", "March", "5 Mar 2024", "Mar 5, 2024", "2024-03-05T10:00:00Z",
            "2024-03-05 10:00",
        ] {
            assert!(is_temporal(s), "{s}");
        }
        for s in ["12", "3.5", "north", "2024-13-01", "v1.2.3", "A-12", "10:30 north"] {
            assert!(!is_temporal(s), "{s}");
        }
    }

    #[test]
    fn classifies_columns() {
        assert_eq!(kind(&["2019", "2020", "2021"]), Kind::Temporal);
        assert_eq!(kind(&["1", "2", "3.5", "1,200"]), Kind::Numeric);
        assert_eq!(kind(&["2019", "2020", "12"]), Kind::Numeric);
        assert_eq!(kind(&["north", "south"]), Kind::Categorical);
        assert_eq!(kind(&["2024-01-01", "n/a"]), Kind::Categorical);
        assert_eq!(kind(&[]), Kind::Categorical);
    }

    #[test]
    fn counts_distinct_and_rows() {
        let s = Shape::of_column(["1", "1.0", "2", "", " 2 "]);
        assert_eq!(s, Shape { kind: Kind::Numeric, distinct: 2, rows: 4 });
    }

    #[test]
    fn reads_quoted_csv() {
        let rows = parse_csv("a,b\r\n\"x, y\",\"say \"\"hi\"\"\"\n\n1,2");
        assert_eq!(rows, vec![vec!["a", "b"], vec!["x, y", "say \"hi\""], vec!["1", "2"]]);
    }
}

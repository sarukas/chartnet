//! The Rust network must match the Python prototype it was ported from.
//! Regenerate the fixture with: python3 python/prototype.py --dump > tests/data/parity.tsv

use chartnet::features::{Kind, Shape};
use chartnet::net::{forward, CLASSES};

#[test]
fn matches_python_prototype() {
    let fixture = include_str!("data/parity.tsv");
    let mut checked = 0;
    for line in fixture.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let shape = Shape {
            kind: Kind::parse(f[0]).unwrap(),
            distinct: f[1].parse().unwrap(),
            rows: f[2].parse().unwrap(),
        };
        let want = [f[3].parse::<f64>().unwrap(), f[4].parse::<f64>().unwrap()];
        let got = forward(&shape.inputs()).probs;
        for i in 0..2 {
            assert!((got[i] - want[i]).abs() < 1e-9, "{line}: got {got:?}");
        }
        checked += 1;
    }
    assert!(checked > 300);
}

fn pick(csv: &str) -> &'static str {
    let rows = chartnet::features::parse_csv(csv);
    let shape = Shape::of_column(rows[1..].iter().map(|r| r[0].as_str()));
    CLASSES[forward(&shape.inputs()).best()]
}

#[test]
fn recommends_from_csv() {
    assert_eq!(pick(include_str!("data/monthly_revenue.csv")), "line");
    assert_eq!(pick(include_str!("data/revenue_by_region.csv")), "bar");
    assert_eq!(pick(include_str!("data/ratings.csv")), "bar");
    assert_eq!(pick(include_str!("data/dose_response.csv")), "line");
}

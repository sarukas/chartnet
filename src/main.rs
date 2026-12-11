use chartnet::features::{parse_csv, Kind, Shape};
use chartnet::net::{self, CLASSES, INPUTS};
use std::io::Read;
use std::process::ExitCode;

const USAGE: &str = "\
chartnet - recommends a bar or line chart with a hand-wired neural network

USAGE:
    chartnet [OPTIONS] <FILE.csv | ->
    chartnet [OPTIONS] --shape <temporal|numeric|categorical> <DISTINCT> <ROWS>

The first CSV row is the header. The x axis is the first column unless
--x names another. Use - to read CSV from standard input.

OPTIONS:
    --x <COLUMN>    x column, by header name or 1-based position
    --explain       print inputs and every activation of the network
    -h, --help      print this help
";

struct Args {
    source: Source,
    x: Option<String>,
    explain: bool,
}

enum Source {
    Csv(String),
    Shape(Shape),
}

fn parse_args(mut argv: impl Iterator<Item = String>) -> Result<Option<Args>, String> {
    let (mut source, mut x, mut explain) = (None, None, false);
    while let Some(arg) = argv.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--explain" => explain = true,
            "--x" => x = Some(argv.next().ok_or("--x needs a column")?),
            "--shape" => {
                let mut next = || argv.next().ok_or("--shape needs <KIND> <DISTINCT> <ROWS>");
                let kind = next()?;
                let kind = Kind::parse(&kind).ok_or(format!("unknown kind '{kind}'"))?;
                let distinct: usize = next()?.parse().map_err(|_| "DISTINCT must be a whole number")?;
                let rows: usize = next()?.parse().map_err(|_| "ROWS must be a whole number")?;
                if distinct > rows {
                    return Err("DISTINCT cannot be larger than ROWS".into());
                }
                source = Some(Source::Shape(Shape { kind, distinct, rows }));
            }
            s if s.starts_with("--") => return Err(format!("unknown option '{s}'")),
            _ if source.is_some() => return Err(format!("unexpected argument '{arg}'")),
            _ => source = Some(Source::Csv(arg)),
        }
    }
    let source = source.ok_or("no input given")?;
    Ok(Some(Args { source, x, explain }))
}

fn shape_from_csv(path: &str, x: Option<&str>) -> Result<(Shape, String), String> {
    let mut text = String::new();
    if path == "-" {
        std::io::stdin().read_to_string(&mut text).map_err(|e| format!("cannot read standard input: {e}"))?;
    } else {
        text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    }
    let rows = parse_csv(&text);
    let (header, body) = rows.split_first().ok_or("the input has no rows")?;
    let col = match x {
        None => 0,
        Some(name) => header
            .iter()
            .position(|h| h.trim() == name)
            .or_else(|| name.parse::<usize>().ok().filter(|n| (1..=header.len()).contains(n)).map(|n| n - 1))
            .ok_or(format!("no column '{name}'; columns are: {}", header.join(", ")))?,
    };
    let shape = Shape::of_column(body.iter().filter_map(|r| r.get(col)).map(String::as_str));
    Ok((shape, header[col].trim().to_string()))
}

fn run() -> Result<(), String> {
    let Some(args) = parse_args(std::env::args().skip(1))? else {
        print!("{USAGE}");
        return Ok(());
    };
    let (shape, column) = match &args.source {
        Source::Csv(path) => shape_from_csv(path, args.x.as_deref())?,
        Source::Shape(s) => (*s, "x".to_string()),
    };
    let inputs = shape.inputs();
    let t = net::forward(&inputs);
    let best = t.best();

    println!("{} ({:.0}%)", CLASSES[best], t.probs[best] * 100.0);
    println!(
        "x = {column}: {}, {} distinct values in {} rows",
        shape.kind.name(), shape.distinct, shape.rows
    );
    if args.explain {
        println!("\ninputs");
        for (name, v) in INPUTS.iter().zip(inputs) {
            println!("  {name:<12} {v:.4}");
        }
        let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join("  ");
        println!("layer 1 (ramp knees, type flags)\n  {}", fmt(&t.h1));
        println!("layer 2 (temporal gate, numeric gate)\n  {}", fmt(&t.h2));
        println!("logits (bar, line)\n  {}", fmt(&t.logits));
        println!("probabilities (bar, line)\n  {}", fmt(&t.probs));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("chartnet: {e}\nRun chartnet --help for usage.");
            ExitCode::FAILURE
        }
    }
}

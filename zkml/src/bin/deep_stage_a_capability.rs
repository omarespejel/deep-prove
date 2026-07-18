use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use zkml::lookup::table::Table;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    stage_a_table: PathBuf,
}

fn ties_even_shift(value: i64, shift: u32) -> i64 {
    let denominator = 1_i64 << shift;
    let magnitude = value.unsigned_abs() as i64;
    let quotient = magnitude / denominator;
    let remainder = magnitude % denominator;
    let doubled = 2 * remainder;
    let rounded = if doubled > denominator || (doubled == denominator && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    };
    if value < 0 { -rounded } else { rounded }
}

fn deep_prove_shift(value: i64, shift: u32) -> i64 {
    (value + (1_i64 << (shift - 1))) >> shift
}

fn emit_json(value: &serde_json::Value) -> Result<()> {
    writeln!(io::stdout().lock(), "{}", serde_json::to_string(value)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let contents = std::fs::read_to_string(&args.stage_a_table)
        .with_context(|| format!("failed to read {}", args.stage_a_table.display()))?;
    let expected = contents
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with("address"))
        .map(|line| {
            let fields = line.split('\t').collect::<Vec<_>>();
            ensure!(fields.len() == 4, "Stage A table row has wrong field count");
            Ok((fields[1].parse::<i64>()?, fields[2].parse::<i64>()?))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        expected.len() == 4096,
        "Stage A table must contain 4096 rows"
    );

    let table = Table::new_silu(256.0, 256.0, 12);
    let mismatches = expected
        .iter()
        .filter_map(|&(input, expected_output)| {
            let actual = table
                .lookup(input)
                .expect("signed i12 input is in table range");
            (actual != expected_output).then_some((input, expected_output, actual))
        })
        .collect::<Vec<_>>();

    emit_json(&serde_json::json!({
        "event": "deep_stage_a_capability",
        "check": "silu_table_exact_match",
        "entries": expected.len(),
        "mismatches": mismatches.len(),
        "first_mismatches": mismatches.iter().take(8).collect::<Vec<_>>(),
        "exact_match": mismatches.is_empty(),
    }))?;

    for shift in [1_u32, 8, 15] {
        let mismatches = (-65_536_i64..=65_536)
            .filter(|&value| ties_even_shift(value, shift) != deep_prove_shift(value, shift))
            .collect::<Vec<_>>();
        emit_json(&serde_json::json!({
            "event": "deep_stage_a_capability",
            "check": "requant_rounding_equivalence",
            "shift": shift,
            "tested_min": -65_536,
            "tested_max": 65_536,
            "mismatches": mismatches.len(),
            "first_mismatches": mismatches.iter().take(8).collect::<Vec<_>>(),
            "exact_match": mismatches.is_empty(),
        }))?;
    }
    Ok(())
}

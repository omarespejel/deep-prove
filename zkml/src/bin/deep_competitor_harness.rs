use std::{hint::black_box, time::Instant};

use anyhow::{Context, Result, ensure};
use ark_bn254::Bn254;
use clap::{Parser, ValueEnum};
use dp_crypto::arkyper::{HyperKZG, transcript::blake3::Blake3Transcript};
use rmp_serde::encode::to_vec_named;
use serde_json::json;
use sha2::{Digest, Sha256};
use tenstore::{GenStore, StorageKey};
use zkml::{
    Element, Prover, ProverContext, Tensor,
    layers::{Layer, einsum::EinSum},
    model::Model,
    padding::pad_model,
    tensor::TensorHandle,
    verify,
};

type F = ark_bn254::Fr;
type Pcs = HyperKZG<Bn254>;
type Transcript = Blake3Transcript;

const D: usize = 256;
const E: usize = 64;
const K: usize = 4;
const SHARED: usize = 2;
const SELECTED: [usize; K] = [0, 11, 22, 33];

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    tokens: usize,
    #[arg(long)]
    run: usize,
    #[arg(long, value_enum, default_value = "fixed-v1")]
    route_mode: RouteMode,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum RouteMode {
    #[value(name = "fixed-v1")]
    Fixed,
    #[value(name = "variable-v1")]
    Variable,
}

impl RouteMode {
    const fn id(self) -> &'static str {
        match self {
            Self::Fixed => "fixed-v1",
            Self::Variable => "variable-v1",
        }
    }
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn gen_i8(n: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as i8
        })
        .collect()
}

fn gen_matrix(seed: u64) -> Vec<Vec<i8>> {
    (0..D)
        .map(|row| gen_i8(D, seed ^ (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
        .collect()
}

fn regular_matrix(expert: usize) -> Vec<Vec<i8>> {
    gen_matrix(0xA11CE + expert as u64 * 17)
}

fn shared_matrix(expert: usize) -> Vec<Vec<i8>> {
    gen_matrix(0x5A5E + expert as u64 * 101)
}

fn inputs(tokens: usize) -> Vec<Vec<i8>> {
    (0..tokens)
        .map(|token| {
            let mut input = vec![0_i8; D];
            input[token] = 1;
            input
        })
        .collect()
}

fn route_for_token(token: usize) -> Vec<usize> {
    let mut route = (0..K)
        .map(|index| (token * 3 + index * 11) % E)
        .collect::<Vec<_>>();
    route.sort_unstable();
    route.dedup();
    assert_eq!(route.len(), K);
    route
}

fn routes(tokens: usize, route_mode: RouteMode) -> Vec<Vec<usize>> {
    match route_mode {
        RouteMode::Fixed => vec![SELECTED.to_vec(); tokens],
        RouteMode::Variable => (0..tokens).map(route_for_token).collect(),
    }
}

fn gating_matrix() -> Vec<Vec<i8>> {
    (0..D)
        .map(|row| {
            let route = route_for_token(row);
            let mut scores = (0..E)
                .map(|expert| -((expert + 1) as i8))
                .collect::<Vec<_>>();
            for (rank, expert) in route.into_iter().enumerate() {
                scores[expert] = 100 - rank as i8;
            }
            scores
        })
        .collect()
}

fn apply_matrix_into(output: &mut [i64], input: &[i8], matrix: &[Vec<i8>]) {
    for (coordinate, row) in matrix.iter().enumerate() {
        let input_value = i64::from(input[coordinate]);
        for (destination, &weight) in output.iter_mut().zip(row) {
            *destination += input_value * i64::from(weight);
        }
    }
}

fn expected_outputs(input_rows: &[Vec<i8>], route_rows: &[Vec<usize>]) -> Vec<Vec<i64>> {
    let shared = (0..SHARED).map(shared_matrix).collect::<Vec<_>>();
    input_rows
        .iter()
        .zip(route_rows)
        .map(|(input, route)| {
            let mut output = vec![0_i64; D];
            for &expert in route {
                apply_matrix_into(&mut output, input, &regular_matrix(expert));
            }
            for matrix in &shared {
                apply_matrix_into(&mut output, input, matrix);
            }
            output
        })
        .collect()
}

fn native_activated_ms(
    input_rows: &[Vec<i8>],
    route_rows: &[Vec<usize>],
    expected: &[Vec<i64>],
) -> Result<f64> {
    let regular = (0..E).map(regular_matrix).collect::<Vec<_>>();
    let shared = (0..SHARED).map(shared_matrix).collect::<Vec<_>>();
    let mut samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let start = Instant::now();
        let outputs = input_rows
            .iter()
            .zip(route_rows)
            .map(|(input, route)| {
                let mut output = vec![0_i64; D];
                for &expert in route {
                    apply_matrix_into(&mut output, input, &regular[expert]);
                }
                for matrix in &shared {
                    apply_matrix_into(&mut output, input, matrix);
                }
                output
            })
            .collect::<Vec<_>>();
        samples.push(start.elapsed().as_secs_f64() * 1_000.0);
        ensure!(outputs == expected, "native output mismatch");
        black_box(outputs);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

fn fixture_sha256(
    input_rows: &[Vec<i8>],
    route_rows: &[Vec<usize>],
    route_mode: RouteMode,
) -> String {
    let mut hasher = Sha256::new();
    if matches!(route_mode, RouteMode::Variable) {
        hasher.update(b"stwo-ml:competitor-variable-route-fixture:v1");
        for value in [D, E, K, SHARED, input_rows.len()] {
            hasher.update((value as u64).to_le_bytes());
        }
        for input in input_rows {
            hasher.update(input.iter().map(|&value| value as u8).collect::<Vec<_>>());
        }
        for row in gating_matrix() {
            hasher.update(row.iter().map(|&value| value as u8).collect::<Vec<_>>());
        }
        for expert in 0..E {
            for row in regular_matrix(expert) {
                hasher.update(row.iter().map(|&value| value as u8).collect::<Vec<_>>());
            }
        }
        for expert in 0..SHARED {
            for row in shared_matrix(expert) {
                hasher.update(row.iter().map(|&value| value as u8).collect::<Vec<_>>());
            }
        }
        for route in route_rows {
            for &expert in route {
                hasher.update((expert as u64).to_le_bytes());
            }
        }
        return hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
    }
    hasher.update(b"stwo-ml:competitor-apply-fixture:v1");
    for value in [D, E, K, SHARED, input_rows.len()] {
        hasher.update((value as u64).to_le_bytes());
    }
    for expert in SELECTED {
        hasher.update((expert as u64).to_le_bytes());
    }
    for input in input_rows {
        hasher.update(input.iter().map(|&value| value as u8).collect::<Vec<_>>());
    }
    for expert in SELECTED {
        for row in regular_matrix(expert) {
            hasher.update(row.iter().map(|&value| value as u8).collect::<Vec<_>>());
        }
    }
    for expert in 0..SHARED {
        for row in shared_matrix(expert) {
            hasher.update(row.iter().map(|&value| value as u8).collect::<Vec<_>>());
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn output_sha256(outputs: &[Vec<i64>]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"stwo-ml:competitor-output:v1");
    hasher.update((outputs.len() as u64).to_le_bytes());
    hasher.update((D as u64).to_le_bytes());
    for output in outputs {
        for &value in output {
            hasher.update(value.to_le_bytes());
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn combined_matrix(route: &[usize]) -> Vec<Vec<i64>> {
    let regular = route
        .iter()
        .copied()
        .map(regular_matrix)
        .collect::<Vec<_>>();
    let shared = (0..SHARED).map(shared_matrix).collect::<Vec<_>>();
    (0..D)
        .map(|row| {
            (0..D)
                .map(|column| {
                    regular
                        .iter()
                        .map(|matrix| i64::from(matrix[row][column]))
                        .chain(shared.iter().map(|matrix| i64::from(matrix[row][column])))
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn tensor_handle(
    shape: Vec<usize>,
    values: Vec<Element>,
    key: String,
) -> Result<TensorHandle<Element>> {
    let tensor = Tensor::new(shape.into(), values)?;
    Ok(TensorHandle::from_tensor(
        StorageKey::from(key),
        GenStore::new_empty(),
        tensor,
    ))
}

fn apply_layer(matrix: Vec<Vec<i64>>, key: String) -> Result<Layer<Element>> {
    Ok(Layer::EinSum(EinSum::<Element>::new_matmul(
        None,
        Some(tensor_handle(
            vec![D, D],
            matrix.into_iter().flatten().collect(),
            key,
        )?),
        false,
        None,
    )?))
}

fn build_model(
    tokens: usize,
    route_mode: RouteMode,
    route_rows: &[Vec<usize>],
) -> Result<Model<Element>> {
    let mut model = Model::<Element>::new_from_input_shapes(vec![vec![tokens, D].into()]);
    match route_mode {
        RouteMode::Fixed => {
            model.add_consecutive_layer(
                apply_layer(
                    combined_matrix(&route_rows[0]),
                    "route_specific_combined_weight".into(),
                )?,
                None,
            )?;
        }
        RouteMode::Variable => {
            let weights = route_rows
                .iter()
                .flat_map(|route| combined_matrix(route).into_iter().flatten())
                .collect::<Vec<_>>();
            let layer = EinSum::<Element>::new(
                "A(tj)@W(tji)->O(ti)".into(),
                vec![Some(tensor_handle(
                    vec![tokens, D, D],
                    weights,
                    "request_specific_combined_weights".into(),
                )?)],
                vec![None],
            )?;
            model.add_consecutive_layer(Layer::EinSum(layer), None)?;
        }
    }
    model.automatic_output_labelling()?;
    pad_model(model)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.tokens.is_power_of_two(),
        "--tokens must be a power of two"
    );
    ensure!(args.tokens <= D, "--tokens must be at most {D}");

    let input_rows = inputs(args.tokens);
    let route_rows = routes(args.tokens, args.route_mode);
    let expected = expected_outputs(&input_rows, &route_rows);
    let digest = fixture_sha256(&input_rows, &route_rows, args.route_mode);
    let output_digest = output_sha256(&expected);
    let native_ms = native_activated_ms(&input_rows, &route_rows, &expected)?;

    let start = Instant::now();
    let model = build_model(args.tokens, args.route_mode, &route_rows)?;
    let model_build_ms = start.elapsed().as_secs_f64() * 1_000.0;

    let start = Instant::now();
    let (prover_ctx, verifier_ctx): (ProverContext<F, Pcs>, _) = model.generate_contexts()?;
    let context_ms = start.elapsed().as_secs_f64() * 1_000.0;

    let input_flat = input_rows
        .iter()
        .flatten()
        .copied()
        .map(i64::from)
        .collect::<Vec<_>>();
    let expected_flat = expected.iter().flatten().copied().collect::<Vec<_>>();
    let start = Instant::now();
    let trace = model.run(
        model.load_input_flat(vec![input_flat])?,
        &mut GenStore::default(),
    )?;
    let inference_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let trace_output = trace
        .outputs()
        .first()
        .context("trace must contain one output")?
        .tensor()?
        .data()
        .clone();
    ensure!(
        trace_output == expected_flat,
        "DeepProve trace output mismatch"
    );

    let start = Instant::now();
    let (proof, io) = Prover::<F, Transcript, Pcs>::prove(&prover_ctx, trace, &model)?;
    let prove_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let start = Instant::now();
    let proof_bytes = to_vec_named(&proof)?.len();
    let serialization_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let request_specific_setup_ms = match args.route_mode {
        RouteMode::Fixed => 0.0,
        RouteMode::Variable => model_build_ms + context_ms,
    };
    let base_online_prover_ms = inference_ms + prove_ms + serialization_ms;
    let online_prover_ms = request_specific_setup_ms + base_online_prover_ms;
    let cold_prover_ms = model_build_ms + context_ms + base_online_prover_ms;

    let start = Instant::now();
    verify::<_, Transcript, _>(&verifier_ctx, proof, io)?;
    let verifier_ms = start.elapsed().as_secs_f64() * 1_000.0;

    println!(
        "{}",
        serde_json::to_string(&json!({
            "event": "competitor_harness_row",
            "system": "deepprove",
            "lane": "real PCS",
            "evidence_scope": "external competitor calibration",
            "profile_scope": "profile-independent",
            "statement": "route_specific_precombined_selected_plus_shared_apply",
            "numeric_policy": "int8_inputs_int8_weights_i64_accumulation",
            "security_profile": "hyperkzg_bn254_default",
            "tokens": args.tokens,
            "route_mode": args.route_mode.id(),
            "d": D,
            "experts": E,
            "top_k": K,
            "shared_experts": SHARED,
            "selected_experts": SELECTED,
            "run": args.run,
            "fixture_sha256": digest,
            "output_sha256": output_digest,
            "model_build_ms": round6(model_build_ms),
            "context_ms": round6(context_ms),
            "request_specific_setup_ms": round6(request_specific_setup_ms),
            "inference_ms": round6(inference_ms),
            "prove_ms": round6(prove_ms),
            "serialization_ms": round6(serialization_ms),
            "online_prover_ms": round6(online_prover_ms),
            "cold_prover_ms": round6(cold_prover_ms),
            "verifier_ms": round6(verifier_ms),
            "receipt_bytes": proof_bytes,
            "receipt_bytes_kind": "rmp_serde_msgpack_named",
            "native_activated_ms": round6(native_ms),
            "online_to_native_ratio": round6(online_prover_ms / native_ms),
            "honest_verified": true,
            "semantic_comparability": "apply-only with route-specific precombined weights; routing and selected-set correctness are not proved",
        }))?
    );
    Ok(())
}

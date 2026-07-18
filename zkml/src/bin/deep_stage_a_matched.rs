#![recursion_limit = "256"]

use std::{
    fmt::Display,
    hint::black_box,
    io::{self, Write},
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    process::Command,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use ark_bn254::Bn254;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use clap::Parser;
use dp_crypto::arkyper::{HyperKZG, transcript::blake3::Blake3Transcript};
use rmp_serde::{decode::from_slice, encode::to_vec_named};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tenstore::{GenStore, StorageKey};
use zkml::{
    Element, IO, Proof, Prover, ProverContext, ScalingFactor, Shape, Tensor,
    iop::context::VerifierContext,
    layers::{
        Layer,
        activation::{Activation, ActivationLayer, lookup_data::ActivationLookupData},
        einsum::EinSum,
        requant::Requant,
    },
    lookup::table::Table,
    model::Model,
    padding::pad_model,
    quantization::ToField,
    tensor::TensorHandle,
    verify,
};

type F = ark_bn254::Fr;
type Pcs = HyperKZG<Bn254>;
type Transcript = Blake3Transcript;
type EvaluatedOutputs = (Vec<Vec<i64>>, Vec<Vec<i64>>);

#[derive(Debug, PartialEq, Eq)]
enum VerifierDisposition {
    Accepted,
    Rejected(String),
    Panicked,
}

fn contain_verifier_call<E: Display>(
    verify_call: impl FnOnce() -> std::result::Result<(), E>,
) -> VerifierDisposition {
    match catch_unwind(AssertUnwindSafe(verify_call)) {
        Ok(Ok(())) => VerifierDisposition::Accepted,
        Ok(Err(error)) => VerifierDisposition::Rejected(error.to_string()),
        Err(_) => VerifierDisposition::Panicked,
    }
}

fn run_verifier(
    verifier_ctx: &VerifierContext<F, Pcs>,
    proof: Proof<F, Pcs>,
    io: IO<F>,
) -> VerifierDisposition {
    contain_verifier_call(|| verify::<_, Transcript, _>(verifier_ctx, proof, io))
}

fn verify_checked(
    verifier_ctx: &VerifierContext<F, Pcs>,
    proof: Proof<F, Pcs>,
    io: IO<F>,
) -> Result<()> {
    match run_verifier(verifier_ctx, proof, io) {
        VerifierDisposition::Accepted => Ok(()),
        VerifierDisposition::Rejected(error) => {
            anyhow::bail!("DeepProve verifier rejected the proof: {error}")
        }
        VerifierDisposition::Panicked => anyhow::bail!(
            "DeepProve verifier panicked while rejecting malformed proof or public input"
        ),
    }
}

const D: usize = 256;
const M: usize = 176;
const E: usize = 64;
const K: usize = 6;
const SHARED_FACTOR: usize = 2;
const SHARED_WIDTH: usize = M * SHARED_FACTOR;
const ROUTE_SLOTS: usize = 8;
const Q15_ONE: i64 = 1 << 15;
const PROJECTION_BITS: usize = 11;
const SWIGLU_PRODUCT_BITS: usize = 20;
const WEIGHTED_DOWN_BITS: usize = 38;
const POLICY_ID: &str = "deepseek-moe-stage-a-i12-swiglu-deepprove-half-up-comparison-v1";

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    tokens: usize,
    #[arg(long)]
    run: usize,
    #[arg(long)]
    stage_a_table: PathBuf,
    #[arg(long)]
    audit_mutated_sumcheck: bool,
    #[arg(long)]
    audit_rebound_io: bool,
    #[arg(long, hide = true)]
    verify_bundle: Option<PathBuf>,
}

#[derive(Clone)]
struct MatrixI8 {
    rows: usize,
    cols: usize,
    values: Vec<i8>,
}

impl MatrixI8 {
    fn at(&self, row: usize, col: usize) -> i8 {
        self.values[row * self.cols + col]
    }
}

#[derive(Clone)]
struct ExpertWeights {
    gate: MatrixI8,
    up: MatrixI8,
    down: MatrixI8,
}

struct PublicTables {
    silu_q8: Vec<i64>,
    exp_q15: Vec<i64>,
    sha256: String,
}

struct Fixture {
    inputs: Vec<Vec<i64>>,
    router: MatrixI8,
    regular: Vec<ExpertWeights>,
    shared: ExpertWeights,
    router_outputs_raw: Vec<Vec<i64>>,
    routes: Vec<Vec<usize>>,
    route_weights_q15: Vec<Vec<i64>>,
    outputs_q8: Vec<Vec<i64>>,
}

struct ExpectedPublicIo<'a> {
    tokens: usize,
    input: &'a [i64],
    expanded_input: &'a [i64],
    selected_gate: &'a [i64],
    selected_up: &'a [i64],
    selected_weighted_down: &'a [i64],
    router: &'a [i64],
    output: &'a [i64],
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn emit_json(value: &Value) -> Result<()> {
    writeln!(io::stdout().lock(), "{}", serde_json::to_string(value)?)?;
    Ok(())
}

fn generated_matrix(rows: usize, cols: usize, seed: u64) -> MatrixI8 {
    let mut state = seed;
    let values = (0..rows * cols)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 61) as i8 % 3) - 1
        })
        .collect();
    MatrixI8 { rows, cols, values }
}

fn generated_expert(input: usize, hidden: usize, seed: u64) -> ExpertWeights {
    ExpertWeights {
        gate: generated_matrix(input, hidden, seed ^ 0x4741_5445),
        up: generated_matrix(input, hidden, seed ^ 0x5550_0001),
        down: generated_matrix(hidden, input, seed ^ 0x444f_574e),
    }
}

fn generated_inputs(tokens: usize) -> Vec<Vec<i64>> {
    (0..tokens)
        .map(|token| {
            let mut state = 0x494e_5055_5400 ^ token as u64;
            (0..D)
                .map(|_| {
                    state = state
                        .wrapping_mul(2_862_933_555_777_941_757)
                        .wrapping_add(3_037_000_493);
                    i64::from(((state >> 60) as i16 % 5) - 2)
                })
                .collect()
        })
        .collect()
}

fn read_tables(path: &PathBuf) -> Result<PublicTables> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let mut silu_q8 = vec![0_i64; 4096];
    let mut exp_q15 = vec![0_i64; 4096];
    let mut rows = 0usize;
    for line in contents.lines() {
        if line.is_empty() || line.starts_with('#') || line.starts_with("address") {
            continue;
        }
        let fields = line.split('\t').collect::<Vec<_>>();
        ensure!(fields.len() == 4, "Stage A table row has wrong field count");
        let address = fields[0].parse::<usize>()?;
        let signed_input = fields[1].parse::<i64>()?;
        ensure!(
            address < 4096,
            "Stage A table address is outside signed i12"
        );
        ensure!(
            signed_input == address as i64 - 2048,
            "Stage A table address mismatch"
        );
        silu_q8[address] = fields[2].parse()?;
        exp_q15[address] = fields[3].parse()?;
        rows += 1;
    }
    ensure!(rows == 4096, "Stage A table must contain 4096 rows");
    let sha256 = Sha256::digest(contents.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(PublicTables {
        silu_q8,
        exp_q15,
        sha256,
    })
}

fn half_up_shift(value: i128, shift: u32) -> Result<i64> {
    let denominator = 1_i128 << shift;
    let rounded = (value + denominator / 2).div_euclid(denominator);
    ensure!(
        (-2048..=2047).contains(&rounded),
        "requant output exceeds signed i12"
    );
    Ok(i64::try_from(rounded)?)
}

fn round_ratio_ties_even(numerator: i128, denominator: i128) -> Result<i128> {
    ensure!(numerator >= 0 && denominator > 0, "invalid softmax ratio");
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let doubled = remainder * 2;
    Ok(
        if doubled > denominator || (doubled == denominator && quotient % 2 == 1) {
            quotient + 1
        } else {
            quotient
        },
    )
}

fn project(input: &[i64], matrix: &MatrixI8) -> Result<Vec<i64>> {
    ensure!(
        input.len() == matrix.rows,
        "projection input shape mismatch"
    );
    (0..matrix.cols)
        .map(|col| {
            input
                .iter()
                .enumerate()
                .try_fold(0_i64, |acc, (row, &value)| {
                    acc.checked_add(value * i64::from(matrix.at(row, col)))
                        .context("projection accumulator overflow")
                })
        })
        .collect()
}

fn canonical_top_k(logits: &[i64]) -> Vec<usize> {
    let mut indices = (0..logits.len()).collect::<Vec<_>>();
    indices.sort_by(|&left, &right| {
        logits[right]
            .cmp(&logits[left])
            .then_with(|| left.cmp(&right))
    });
    indices.truncate(K);
    indices
}

fn route_from_raw(raw: &[i64], tables: &PublicTables) -> Result<(Vec<usize>, Vec<i64>)> {
    let logits = raw
        .iter()
        .map(|&value| half_up_shift(i128::from(value), 1))
        .collect::<Result<Vec<_>>>()?;
    let route = canonical_top_k(&logits);
    let max = logits.iter().copied().max().context("empty router row")?;
    let exp = logits
        .iter()
        .map(|&value| {
            let input = value - max;
            ensure!(
                (-2048..=2047).contains(&input),
                "exp input exceeds signed i12"
            );
            Ok(tables.exp_q15[(input + 2048) as usize])
        })
        .collect::<Result<Vec<_>>>()?;
    let denominator = exp.iter().map(|&value| i128::from(value)).sum::<i128>();
    let all_weights = exp
        .iter()
        .map(|&value| {
            i64::try_from(round_ratio_ties_even(
                i128::from(value) * i128::from(Q15_ONE),
                denominator,
            )?)
            .map_err(Into::into)
        })
        .collect::<Result<Vec<_>>>()?;
    let selected_weights = route.iter().map(|&expert| all_weights[expert]).collect();
    Ok((route, selected_weights))
}

fn evaluate_expert(
    input: &[i64],
    expert: &ExpertWeights,
    tables: &PublicTables,
) -> Result<Vec<i64>> {
    let gate = project(input, &expert.gate)?
        .into_iter()
        .map(|value| half_up_shift(i128::from(value), 1))
        .collect::<Result<Vec<_>>>()?;
    let up = project(input, &expert.up)?
        .into_iter()
        .map(|value| half_up_shift(i128::from(value), 1))
        .collect::<Result<Vec<_>>>()?;
    let hidden = gate
        .iter()
        .zip(up)
        .map(|(&gate, up)| {
            let silu = tables.silu_q8[(gate + 2048) as usize];
            half_up_shift(i128::from(silu) * i128::from(up), 8)
        })
        .collect::<Result<Vec<_>>>()?;
    project(&hidden, &expert.down)
}

fn build_fixture(tokens: usize, tables: &PublicTables) -> Result<Fixture> {
    let inputs = generated_inputs(tokens);
    let router = generated_matrix(D, E, 0x524f_5554_4552);
    let regular = (0..E)
        .map(|expert| generated_expert(D, M, 0x4558_5045_5254 ^ expert as u64))
        .collect::<Vec<_>>();
    let shared = generated_expert(D, SHARED_WIDTH, 0x5348_4152_4544);
    let mut router_outputs_raw = Vec::with_capacity(tokens);
    let mut routes = Vec::with_capacity(tokens);
    let mut route_weights_q15 = Vec::with_capacity(tokens);
    let mut outputs_q8 = Vec::with_capacity(tokens);
    for input in &inputs {
        let raw = project(input, &router)?;
        let (route, weights) = route_from_raw(&raw, tables)?;
        let shared_output = evaluate_expert(input, &shared, tables)?;
        let mut accumulator = shared_output
            .iter()
            .map(|&value| i128::from(value) << 15)
            .collect::<Vec<_>>();
        for (&expert, &weight) in route.iter().zip(&weights) {
            let output = evaluate_expert(input, &regular[expert], tables)?;
            for (acc, value) in accumulator.iter_mut().zip(output) {
                *acc += i128::from(weight) * i128::from(value);
            }
        }
        let output = accumulator
            .into_iter()
            .map(|value| half_up_shift(value, 15))
            .collect::<Result<Vec<_>>>()?;
        router_outputs_raw.push(raw);
        routes.push(route);
        route_weights_q15.push(weights);
        outputs_q8.push(output);
    }
    Ok(Fixture {
        inputs,
        router,
        regular,
        shared,
        router_outputs_raw,
        routes,
        route_weights_q15,
        outputs_q8,
    })
}

fn tensor_handle(
    shape: Vec<usize>,
    values: Vec<Element>,
    key: &str,
) -> Result<TensorHandle<Element>> {
    let tensor = Tensor::new(shape.into(), values)?;
    Ok(TensorHandle::from_tensor(
        StorageKey::from(key.to_owned()),
        GenStore::new_empty(),
        tensor,
    ))
}

fn requant_layer(shift: u32, intermediate_bits: usize) -> Layer<Element> {
    let scaling = ScalingFactor::from_absolute_max(1.0, Some((-2048, 2047)));
    Layer::Requant(Requant::from_multiplier(
        2_f32.powi(-(shift as i32)),
        intermediate_bits,
        scaling,
    ))
}

fn swiglu_layer() -> Layer<Element> {
    let data = ActivationLookupData::new(
        15,
        1 << 15,
        12,
        0,
        Table::new_silu(256.0, 256.0, 12),
        true,
        1,
    );
    Layer::Activation(Activation::new_for_glu(ActivationLayer::Silu(
        Some(data),
        PhantomData,
    )))
}

fn selected_gate_up(fixture: &Fixture) -> (Vec<Element>, Vec<Element>) {
    let mut gate = Vec::with_capacity(fixture.inputs.len() * ROUTE_SLOTS * D * SHARED_WIDTH);
    let mut up = Vec::with_capacity(gate.capacity());
    for slot in 0..ROUTE_SLOTS {
        for token in 0..fixture.inputs.len() {
            let expert = if slot < K {
                Some(&fixture.regular[fixture.routes[token][slot]])
            } else if slot == K {
                Some(&fixture.shared)
            } else {
                None
            };
            for row in 0..D {
                for col in 0..SHARED_WIDTH {
                    gate.push(
                        expert
                            .filter(|expert| col < expert.gate.cols)
                            .map_or(0, |expert| i64::from(expert.gate.at(row, col))),
                    );
                    up.push(
                        expert
                            .filter(|expert| col < expert.up.cols)
                            .map_or(0, |expert| i64::from(expert.up.at(row, col))),
                    );
                }
            }
        }
    }
    (gate, up)
}

fn selected_weighted_down(fixture: &Fixture) -> Vec<Element> {
    let mut down = Vec::with_capacity(fixture.inputs.len() * ROUTE_SLOTS * SHARED_WIDTH * D);
    for slot in 0..ROUTE_SLOTS {
        for token in 0..fixture.inputs.len() {
            let expert = if slot < K {
                Some(&fixture.regular[fixture.routes[token][slot]])
            } else if slot == K {
                Some(&fixture.shared)
            } else {
                None
            };
            let coefficient = if slot < K {
                fixture.route_weights_q15[token][slot]
            } else if slot == K {
                Q15_ONE
            } else {
                0
            };
            for row in 0..SHARED_WIDTH {
                for col in 0..D {
                    down.push(
                        expert
                            .filter(|expert| row < expert.down.rows)
                            .map_or(0, |expert| {
                                i64::from(expert.down.at(row, col)) * coefficient
                            }),
                    );
                }
            }
        }
    }
    down
}

fn expanded_inputs(fixture: &Fixture) -> Vec<Element> {
    (0..ROUTE_SLOTS)
        .flat_map(|_| {
            fixture
                .inputs
                .iter()
                .flat_map(|input| input.iter().copied())
        })
        .collect()
}

fn token_selector(tokens: usize) -> Vec<Element> {
    (0..ROUTE_SLOTS)
        .flat_map(|_| {
            (0..tokens).flat_map(move |source_token| {
                (0..tokens).map(move |output_token| Element::from(source_token == output_token))
            })
        })
        .collect()
}

fn build_model(fixture: &Fixture) -> Result<Model<Element>> {
    let tokens = fixture.inputs.len();
    let expanded_tokens = ROUTE_SLOTS * tokens;
    let mut model = Model::<Element>::new_from_input_shapes(vec![
        vec![tokens, D].into(),
        vec![expanded_tokens, D].into(),
        vec![expanded_tokens, D, SHARED_WIDTH].into(),
        vec![expanded_tokens, D, SHARED_WIDTH].into(),
        vec![expanded_tokens, SHARED_WIDTH, D].into(),
    ]);

    let router = EinSum::<Element>::new(
        "X(td)@W(de)->S(te)".into(),
        vec![Some(tensor_handle(
            vec![D, E],
            fixture
                .router
                .values
                .iter()
                .map(|&value| i64::from(value))
                .collect(),
            "stage_a_router_weight",
        )?)],
        vec![None],
    )?;
    let router = model.add_layer_from_model_input(Layer::EinSum(router), 0)?;

    let gate = EinSum::<Element>::new("X(bd)@G(bdh)->GO(bh)".into(), vec![None], vec![None])?;
    let gate = model.add_layer_from_model_inputs(Layer::EinSum(gate), [1, 2])?;
    let gate = model.add_consecutive_layer(requant_layer(1, PROJECTION_BITS), Some(gate))?;

    let up = EinSum::<Element>::new("X(bd)@U(bdh)->UO(bh)".into(), vec![None], vec![None])?;
    let up = model.add_layer_from_model_inputs(Layer::EinSum(up), [1, 3])?;
    let up = model.add_consecutive_layer(requant_layer(1, PROJECTION_BITS), Some(up))?;

    let hidden = model.add_layer_from_outputs(swiglu_layer(), &[(gate, 0), (up, 0)])?;
    let hidden =
        model.add_consecutive_layer(requant_layer(8, SWIGLU_PRODUCT_BITS), Some(hidden))?;

    let down = EinSum::<Element>::new("H(bh)@W(bhd)->V(bd)".into(), vec![None], vec![None])?;
    let down = model.add_consecutive_layer(Layer::EinSum(down), Some(hidden))?;
    model.connect_model_input_to_port(4, down, 1)?;
    let aggregate = EinSum::<Element>::new(
        "V(bd)@C(bt)->Y(td)".into(),
        vec![Some(tensor_handle(
            vec![expanded_tokens, tokens],
            token_selector(tokens),
            "stage_a_token_selector",
        )?)],
        vec![None],
    )?;
    let aggregate = model.add_consecutive_layer(Layer::EinSum(aggregate), Some(down))?;
    let output =
        model.add_consecutive_layer(requant_layer(15, WEIGHTED_DOWN_BITS), Some(aggregate))?;
    model.add_output_from_node(router, 0, 0)?;
    model.add_output_from_node(output, 0, 1)?;
    pad_model(model)
}

fn flatten(rows: &[Vec<i64>]) -> Vec<i64> {
    rows.iter().flatten().copied().collect()
}

fn fixture_sha256(fixture: &Fixture, table_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"stwo-ml:production-moe-stage-a:matched-fixture:v1");
    for value in [fixture.inputs.len(), D, M, E, K, SHARED_FACTOR] {
        hasher.update((value as u64).to_le_bytes());
    }
    hasher.update(POLICY_ID.as_bytes());
    hasher.update(table_sha256.as_bytes());
    for input in &fixture.inputs {
        for &value in input {
            hasher.update(value.to_le_bytes());
        }
    }
    for &value in &fixture.router.values {
        hasher.update(value.to_le_bytes());
    }
    for expert in fixture
        .regular
        .iter()
        .chain(std::iter::once(&fixture.shared))
    {
        for matrix in [&expert.gate, &expert.up, &expert.down] {
            for &value in &matrix.values {
                hasher.update(value.to_le_bytes());
            }
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn output_sha256(router: &[Vec<i64>], output: &[Vec<i64>]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"stwo-ml:production-moe-stage-a:matched-public-output:v1");
    for rows in [router, output] {
        hasher.update((rows.len() as u64).to_le_bytes());
        for row in rows {
            hasher.update((row.len() as u64).to_le_bytes());
            for &value in row {
                hasher.update(value.to_le_bytes());
            }
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn evaluate_existing_fixture(fixture: &Fixture, tables: &PublicTables) -> Result<EvaluatedOutputs> {
    let mut router_outputs = Vec::with_capacity(fixture.inputs.len());
    let mut outputs = Vec::with_capacity(fixture.inputs.len());
    for input in &fixture.inputs {
        let raw = project(input, &fixture.router)?;
        let (route, weights) = route_from_raw(&raw, tables)?;
        let shared_output = evaluate_expert(input, &fixture.shared, tables)?;
        let mut accumulator = shared_output
            .iter()
            .map(|&value| i128::from(value) << 15)
            .collect::<Vec<_>>();
        for (&expert, &weight) in route.iter().zip(&weights) {
            let output = evaluate_expert(input, &fixture.regular[expert], tables)?;
            for (acc, value) in accumulator.iter_mut().zip(output) {
                *acc += i128::from(weight) * i128::from(value);
            }
        }
        outputs.push(
            accumulator
                .into_iter()
                .map(|value| half_up_shift(value, 15))
                .collect::<Result<Vec<_>>>()?,
        );
        router_outputs.push(raw);
    }
    Ok((router_outputs, outputs))
}

fn native_ms(fixture: &Fixture, tables: &PublicTables) -> Result<f64> {
    let mut samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let start = Instant::now();
        let (router_outputs, outputs) = evaluate_existing_fixture(fixture, tables)?;
        samples.push(start.elapsed().as_secs_f64() * 1_000.0);
        ensure!(router_outputs == fixture.router_outputs_raw);
        ensure!(outputs == fixture.outputs_q8);
        black_box(outputs);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

fn assert_trace_outputs(
    outputs: &[TensorHandle<Element>],
    expected_router: &[i64],
    expected_output: &[i64],
) -> Result<()> {
    ensure!(
        outputs.len() == 2,
        "matched model must expose exactly two outputs"
    );
    let mut saw_router = false;
    let mut saw_output = false;
    for handle in outputs {
        let tensor = handle.tensor()?;
        let data = tensor.data();
        if data.len() == expected_router.len() {
            ensure!(
                data == expected_router,
                "DeepProve raw router output mismatch"
            );
            saw_router = true;
        } else if data.len() == expected_output.len() {
            ensure!(data == expected_output, "DeepProve final output mismatch");
            saw_output = true;
        } else {
            anyhow::bail!("DeepProve emitted an unexpected output shape");
        }
    }
    ensure!(
        saw_router && saw_output,
        "DeepProve did not expose both public outputs"
    );
    Ok(())
}

fn assert_public_tensor<T: ToField<F>>(
    tensor: &Tensor<T>,
    expected_shape: &[usize],
    expected: &[i64],
    label: &str,
) -> Result<()> {
    let expected_shape = Shape::from_it(expected_shape);
    ensure!(
        tensor.unpadded_shape() == &expected_shape,
        "DeepProve {label} unpadded shape mismatch: got {:?}, expected {:?}",
        tensor.unpadded_shape(),
        expected_shape
    );
    ensure!(
        expected_shape.iter().product::<usize>() == expected.len(),
        "DeepProve {label} expected tensor length does not match its shape"
    );
    let padded_shape = tensor.shape().iter().copied().collect::<Vec<_>>();
    let live_shape = expected_shape.iter().copied().collect::<Vec<_>>();
    ensure!(
        padded_shape.len() == live_shape.len()
            && padded_shape
                .iter()
                .zip(&live_shape)
                .all(|(padded, live)| padded >= live),
        "DeepProve {label} padded shape is incompatible with its live shape"
    );
    ensure!(
        padded_shape.iter().product::<usize>() == tensor.data().len(),
        "DeepProve {label} padded tensor length does not match its shape"
    );
    for (index, actual) in tensor.data().iter().enumerate() {
        let mut remaining = index;
        let mut expected_index = 0usize;
        let mut expected_stride = 1usize;
        let mut is_padding = false;
        for (&padded_dim, &live_dim) in padded_shape.iter().zip(&live_shape).rev() {
            let coordinate = remaining % padded_dim;
            remaining /= padded_dim;
            is_padding |= coordinate >= live_dim;
            expected_index += coordinate.min(live_dim) * expected_stride;
            expected_stride *= live_dim;
        }
        let expected_value = if is_padding {
            0
        } else {
            expected[expected_index]
        };
        let expected: F = expected_value.to_field();
        ensure!(
            actual.to_field() == expected,
            "DeepProve {label} public value mismatch at index {index}"
        );
    }
    Ok(())
}

fn assert_public_io(io: &IO<F>, expected: &ExpectedPublicIo<'_>) -> Result<()> {
    ensure!(
        io.input.len() == 5,
        "DeepProve public IO must contain exactly five inputs"
    );
    ensure!(
        io.output.len() == 2,
        "DeepProve public IO must contain exactly two outputs"
    );
    assert_public_tensor(
        &io.input[0],
        &[expected.tokens, D],
        expected.input,
        "original input",
    )?;
    assert_public_tensor(
        &io.input[1],
        &[ROUTE_SLOTS * expected.tokens, D],
        expected.expanded_input,
        "verifier-derived route-major input",
    )?;
    assert_public_tensor(
        &io.input[2],
        &[ROUTE_SLOTS * expected.tokens, D, SHARED_WIDTH],
        expected.selected_gate,
        "verifier-derived selected gate weights",
    )?;
    assert_public_tensor(
        &io.input[3],
        &[ROUTE_SLOTS * expected.tokens, D, SHARED_WIDTH],
        expected.selected_up,
        "verifier-derived selected up weights",
    )?;
    assert_public_tensor(
        &io.input[4],
        &[ROUTE_SLOTS * expected.tokens, SHARED_WIDTH, D],
        expected.selected_weighted_down,
        "verifier-derived selected weighted-down weights",
    )?;
    assert_public_tensor(
        &io.output[0],
        &[expected.tokens, E],
        expected.router,
        "raw router output",
    )?;
    assert_public_tensor(
        &io.output[1],
        &[expected.tokens, D],
        expected.output,
        "final MoE output",
    )?;
    Ok(())
}

fn audit_rebound_public_io(
    verifier_ctx: &zkml::iop::context::VerifierContext<F, Pcs>,
    proof: &Proof<F, Pcs>,
    io: &IO<F>,
) -> Result<Value> {
    let probes = [
        ("original_input", true, 0),
        ("route_major_input", true, 1),
        ("selected_gate_weights", true, 2),
        ("selected_up_weights", true, 3),
        ("selected_weighted_down", true, 4),
        ("raw_router_output", false, 0),
        ("final_moe_output", false, 1),
    ];
    let mut results = Vec::with_capacity(probes.len());
    for (label, is_input, tensor_index) in probes {
        let mut rebound = io.clone();
        let tensors = if is_input {
            &mut rebound.input
        } else {
            &mut rebound.output
        };
        let tensor = tensors
            .get_mut(tensor_index)
            .with_context(|| format!("missing public tensor for {label}"))?;
        ensure!(
            !tensor.data().is_empty(),
            "cannot probe empty public tensor {label}"
        );
        let rebound_value = tensor.data()[0].to_field() + F::from(1_u64);
        tensor[0] = rebound_value.into();
        let outcome = run_verifier(verifier_ctx, proof.clone(), rebound);
        let (classification, error) = match outcome {
            VerifierDisposition::Panicked => ("rejected_after_contained_panic", None),
            VerifierDisposition::Rejected(error) => ("rejected_without_panic", Some(error)),
            VerifierDisposition::Accepted => ("rebound_public_value_accepted", None),
        };
        ensure!(
            classification != "rebound_public_value_accepted",
            "DeepProve accepted a proof after rebinding {label}"
        );
        results.push(json!({
            "public_tensor": label,
            "mutation": "first_element_plus_one",
            "classification": classification,
            "error": error,
        }));
    }
    Ok(json!({
        "event": "deep_stage_a_rebound_io_probe",
        "probes": results,
        "deepprove_commit": "9d1a53e2ef49ffa2c902b8689cd3c58057a4e662",
    }))
}

fn mutate_first_iop_message(value: &mut Value) -> Result<bool> {
    match value {
        Value::Object(fields) => {
            if let Some(Value::Array(rounds)) = fields.get_mut("proofs")
                && let Some(Value::Object(round)) = rounds.first_mut()
                && let Some(Value::Array(encoded)) = round.get_mut("evaluations")
            {
                let bytes = encoded
                    .iter()
                    .map(|byte| {
                        byte.as_u64()
                            .and_then(|value| u8::try_from(value).ok())
                            .context("sumcheck evaluation byte is not a u8")
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut evaluations = Vec::<F>::deserialize_compressed(bytes.as_slice())?;
                ensure!(
                    evaluations.len() >= 2,
                    "sumcheck round has fewer than two evaluations"
                );
                evaluations[0] += F::from(1_u64);
                let mut mutated = Vec::new();
                evaluations.serialize_compressed(&mut mutated)?;
                *encoded = mutated
                    .into_iter()
                    .map(|byte| Value::from(u64::from(byte)))
                    .collect();
                return Ok(true);
            }
            for child in fields.values_mut() {
                if mutate_first_iop_message(child)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Value::Array(values) => {
            for child in values {
                if mutate_first_iop_message(child)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

fn proof_with_mutated_sumcheck(proof: &Proof<F, Pcs>) -> Result<Proof<F, Pcs>> {
    let mut serialized = serde_json::to_value(proof)?;
    ensure!(
        mutate_first_iop_message(&mut serialized)?,
        "proof did not contain a serialized IOP message"
    );
    Ok(serde_json::from_value(serialized)?)
}

fn run_independent_verifier(
    args: &Args,
    tables: &PublicTables,
    bundle_path: &PathBuf,
) -> Result<()> {
    let fixture_start = Instant::now();
    let fixture = build_fixture(args.tokens, tables)?;
    let fixture_validation_ms = fixture_start.elapsed().as_secs_f64() * 1_000.0;
    let fixture_digest = fixture_sha256(&fixture, &tables.sha256);
    let output_digest = output_sha256(&fixture.router_outputs_raw, &fixture.outputs_q8);
    let input_flat = flatten(&fixture.inputs);
    let expanded_input_flat = expanded_inputs(&fixture);
    let expected_router = flatten(&fixture.router_outputs_raw);
    let expected_output = flatten(&fixture.outputs_q8);

    let bundle_read_start = Instant::now();
    let bundle_bytes = std::fs::read(bundle_path)
        .with_context(|| format!("failed to read verifier bundle {}", bundle_path.display()))?;
    let (proof, io, verifier_ctx): (Proof<F, Pcs>, IO<F>, VerifierContext<F, Pcs>) =
        from_slice(&bundle_bytes)?;
    let bundle_read_ms = bundle_read_start.elapsed().as_secs_f64() * 1_000.0;

    let route_derivation_start = Instant::now();
    for (token, raw) in fixture.router_outputs_raw.iter().enumerate() {
        let (route, weights) = route_from_raw(raw, tables)?;
        ensure!(route == fixture.routes[token]);
        ensure!(weights == fixture.route_weights_q15[token]);
    }
    let route_derivation_ms = route_derivation_start.elapsed().as_secs_f64() * 1_000.0;

    let selected_materialization_start = Instant::now();
    let (selected_gate, selected_up) = selected_gate_up(&fixture);
    let selected_weighted_down = selected_weighted_down(&fixture);
    let selected_materialization_ms =
        selected_materialization_start.elapsed().as_secs_f64() * 1_000.0;

    let public_io_binding_start = Instant::now();
    assert_public_io(
        &io,
        &ExpectedPublicIo {
            tokens: args.tokens,
            input: &input_flat,
            expanded_input: &expanded_input_flat,
            selected_gate: &selected_gate,
            selected_up: &selected_up,
            selected_weighted_down: &selected_weighted_down,
            router: &expected_router,
            output: &expected_output,
        },
    )?;
    let public_io_binding_ms = public_io_binding_start.elapsed().as_secs_f64() * 1_000.0;

    let cryptographic_verify_start = Instant::now();
    verify_checked(&verifier_ctx, proof, io)?;
    let cryptographic_verifier_ms = cryptographic_verify_start.elapsed().as_secs_f64() * 1_000.0;
    let request_specific_setup_ms = route_derivation_ms + selected_materialization_ms;
    let verifier_boundary_ms =
        request_specific_setup_ms + public_io_binding_ms + cryptographic_verifier_ms;

    emit_json(&json!({
        "event": "deep_stage_a_independent_verifier_row",
        "tokens": args.tokens,
        "run": args.run,
        "fixture_sha256": fixture_digest,
        "output_sha256": output_digest,
        "table_sha256": tables.sha256,
        "fixture_validation_ms_excluded": round6(fixture_validation_ms),
        "bundle_read_ms_excluded": round6(bundle_read_ms),
        "public_io_binding_ms": round6(public_io_binding_ms),
        "route_derivation_ms": round6(route_derivation_ms),
        "selected_materialization_ms": round6(selected_materialization_ms),
        "request_specific_setup_ms": round6(request_specific_setup_ms),
        "cryptographic_verifier_ms": round6(cryptographic_verifier_ms),
        "verifier_boundary_ms": round6(verifier_boundary_ms),
        "reusable_verifier_context_deserialized": true,
        "honest_verified": true,
    }))?;
    Ok(())
}

fn fresh_verifier_row(
    args: &Args,
    proof: &Proof<F, Pcs>,
    io: &IO<F>,
    verifier_ctx: &VerifierContext<F, Pcs>,
) -> Result<Value> {
    let bundle_path = std::env::temp_dir().join(format!(
        "deep-stage-a-verify-{}-{}-{}.msgpack",
        std::process::id(),
        args.tokens,
        args.run
    ));
    std::fs::write(&bundle_path, to_vec_named(&(proof, io, verifier_ctx))?)?;
    let verifier_start = Instant::now();
    let output = Command::new(std::env::current_exe()?)
        .args([
            "--tokens",
            &args.tokens.to_string(),
            "--run",
            &args.run.to_string(),
            "--stage-a-table",
            &args.stage_a_table.display().to_string(),
            "--verify-bundle",
            &bundle_path.display().to_string(),
        ])
        .output();
    let verifier_process_wall_ms = verifier_start.elapsed().as_secs_f64() * 1_000.0;
    let _ = std::fs::remove_file(&bundle_path);
    let output = output.context("failed to launch the independent verifier process")?;
    ensure!(
        output.status.success(),
        "independent verifier failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout)?;
    let mut rows = stdout
        .lines()
        .filter(|line| line.trim_start().starts_with('{'))
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .filter(|row| row["event"] == "deep_stage_a_independent_verifier_row")
        .collect::<Vec<_>>();
    ensure!(
        rows.len() == 1,
        "expected one independent verifier row, found {}",
        rows.len()
    );
    let mut row = rows.remove(0);
    row["process_wall_ms"] = json!(round6(verifier_process_wall_ms));
    Ok(row)
}

fn json_f64(row: &Value, field: &str) -> Result<f64> {
    row[field]
        .as_f64()
        .with_context(|| format!("independent verifier row is missing numeric {field}"))
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        [1, 4, 8, 16, 32].contains(&args.tokens),
        "tokens must be one of 1,4,8,16,32"
    );
    let tables = read_tables(&args.stage_a_table)?;
    if let Some(bundle_path) = &args.verify_bundle {
        return run_independent_verifier(&args, &tables, bundle_path);
    }

    let fixture_start = Instant::now();
    let fixture = build_fixture(args.tokens, &tables)?;
    let fixture_setup_ms = fixture_start.elapsed().as_secs_f64() * 1_000.0;
    let native_activated_ms = native_ms(&fixture, &tables)?;
    let fixture_digest = fixture_sha256(&fixture, &tables.sha256);
    let output_digest = output_sha256(&fixture.router_outputs_raw, &fixture.outputs_q8);

    let route_derivation_start = Instant::now();
    for (token, raw) in fixture.router_outputs_raw.iter().enumerate() {
        let (route, weights) = route_from_raw(raw, &tables)?;
        ensure!(route == fixture.routes[token]);
        ensure!(weights == fixture.route_weights_q15[token]);
    }
    let route_derivation_ms = route_derivation_start.elapsed().as_secs_f64() * 1_000.0;
    let model_start = Instant::now();
    let model = build_model(&fixture)?;
    let model_build_ms = model_start.elapsed().as_secs_f64() * 1_000.0;
    let context_start = Instant::now();
    let (prover_ctx, prover_side_verifier_ctx): (ProverContext<F, Pcs>, _) =
        model.generate_contexts()?;
    let context_ms = context_start.elapsed().as_secs_f64() * 1_000.0;
    let verifier_context_serialized = to_vec_named(&prover_side_verifier_ctx)?;
    let verifier_context_bytes = verifier_context_serialized.len();
    let verifier_context_sha256 = Sha256::digest(&verifier_context_serialized)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();

    let input_flat = flatten(&fixture.inputs);
    let expanded_input_flat = expanded_inputs(&fixture);
    let expected_router = flatten(&fixture.router_outputs_raw);
    let expected_output = flatten(&fixture.outputs_q8);
    let selected_materialization_start = Instant::now();
    let (selected_gate, selected_up) = selected_gate_up(&fixture);
    let selected_weighted_down = selected_weighted_down(&fixture);
    let trace_inputs = vec![
        input_flat.clone(),
        expanded_input_flat.clone(),
        selected_gate.clone(),
        selected_up.clone(),
        selected_weighted_down.clone(),
    ];
    let selected_materialization_ms =
        selected_materialization_start.elapsed().as_secs_f64() * 1_000.0;
    let inference_start = Instant::now();
    let trace = model.run(
        model.load_input_flat(trace_inputs)?,
        &mut GenStore::default(),
    )?;
    let inference_ms = inference_start.elapsed().as_secs_f64() * 1_000.0;
    assert_trace_outputs(trace.outputs(), &expected_router, &expected_output)?;

    let prove_start = Instant::now();
    let (proof, io) = Prover::<F, Transcript, Pcs>::prove(&prover_ctx, trace, &model)?;
    let prove_ms = prove_start.elapsed().as_secs_f64() * 1_000.0;
    let public_io_binding_start = Instant::now();
    assert_public_io(
        &io,
        &ExpectedPublicIo {
            tokens: args.tokens,
            input: &input_flat,
            expanded_input: &expanded_input_flat,
            selected_gate: &selected_gate,
            selected_up: &selected_up,
            selected_weighted_down: &selected_weighted_down,
            router: &expected_router,
            output: &expected_output,
        },
    )?;
    let public_io_binding_ms = public_io_binding_start.elapsed().as_secs_f64() * 1_000.0;
    let serialization_start = Instant::now();
    let proof_bytes = to_vec_named(&proof)?.len();
    let public_io_bytes = to_vec_named(&io)?.len();
    let total_transmitted_bytes = to_vec_named(&(&proof, &io))?.len();
    let serialization_ms = serialization_start.elapsed().as_secs_f64() * 1_000.0;
    let independent_verifier = fresh_verifier_row(&args, &proof, &io, &prover_side_verifier_ctx)?;
    ensure!(
        independent_verifier["fixture_sha256"] == fixture_digest,
        "independent verifier fixture digest mismatch"
    );
    ensure!(
        independent_verifier["output_sha256"] == output_digest,
        "independent verifier output digest mismatch"
    );
    ensure!(
        independent_verifier["table_sha256"] == tables.sha256,
        "independent verifier table digest mismatch"
    );
    ensure!(
        independent_verifier["honest_verified"] == true,
        "independent verifier did not verify the honest proof"
    );
    let verifier_route_derivation_ms = json_f64(&independent_verifier, "route_derivation_ms")?;
    let verifier_selected_materialization_ms =
        json_f64(&independent_verifier, "selected_materialization_ms")?;
    let verifier_request_setup_ms = json_f64(&independent_verifier, "request_specific_setup_ms")?;
    let independent_public_io_binding_ms = json_f64(&independent_verifier, "public_io_binding_ms")?;
    let verifier_ms = json_f64(&independent_verifier, "cryptographic_verifier_ms")?;
    let verifier_boundary_ms = json_f64(&independent_verifier, "verifier_boundary_ms")?;
    let verifier_process_wall_ms = json_f64(&independent_verifier, "process_wall_ms")?;

    if args.audit_mutated_sumcheck {
        let mutated = proof_with_mutated_sumcheck(&proof)?;
        let outcome = run_verifier(&prover_side_verifier_ctx, mutated, io.clone());
        let (classification, error) = match outcome {
            VerifierDisposition::Panicked => ("rejected_after_contained_panic", None),
            VerifierDisposition::Rejected(error) => ("rejected_without_panic", Some(error)),
            VerifierDisposition::Accepted => ("mutated_proof_accepted", None),
        };
        emit_json(&json!({
            "event": "deep_stage_a_mutated_sumcheck_probe",
            "classification": classification,
            "error": error,
            "deepprove_commit": "9d1a53e2ef49ffa2c902b8689cd3c58057a4e662",
        }))?;
        ensure!(
            classification != "mutated_proof_accepted",
            "DeepProve accepted a proof with a mutated sumcheck message"
        );
    }
    if args.audit_rebound_io {
        emit_json(&audit_rebound_public_io(
            &prover_side_verifier_ctx,
            &proof,
            &io,
        )?)?;
    }
    let prover_side_verify_start = Instant::now();
    verify_checked(&prover_side_verifier_ctx, proof, io)?;
    let prover_side_verifier_ms = prover_side_verify_start.elapsed().as_secs_f64() * 1_000.0;

    let model_setup_ms = model_build_ms + context_ms;
    let request_specific_setup_ms = route_derivation_ms + selected_materialization_ms;
    let online_prover_ms = request_specific_setup_ms + inference_ms + prove_ms + serialization_ms;
    emit_json(&json!({
        "event": "deep_stage_a_matched_row",
        "system": "deepprove",
        "lane": "real PCS",
        "evidence_scope": "matched_router_to_output_external_baseline",
        "statement": "raw_router_projection_plus_verifier_derived_public_selected_weights_plus_selected_regular_and_widened_shared_swiglu_plus_down_projection_plus_weighted_output_requant",
        "numeric_policy": POLICY_ID,
        "selection_binding": "verifier derives canonical routes, route weights, selected public weight tensors, and route-major expanded input from the fixed model and claimed raw router output before verification",
        "security_profile": "hyperkzg_bn254_test_setup_benchmark_only",
        "pcs_setup_scope": "reusable_route_independent_benchmark_test_setup",
        "route_mode": "variable-v1",
        "request_specific_context": false,
        "request_specific_public_operands": true,
        "expanded_route_slots": ROUTE_SLOTS,
        "active_route_slots": K + 1,
        "tokens": args.tokens,
        "d": D,
        "m": M,
        "experts": E,
        "top_k": K,
        "shared_factor": SHARED_FACTOR,
        "shared_width": SHARED_WIDTH,
        "run": args.run,
        "fixture_sha256": fixture_digest,
        "output_sha256": output_digest,
        "table_sha256": tables.sha256,
        "fixture_setup_ms": round6(fixture_setup_ms),
        "route_derivation_ms": round6(route_derivation_ms),
        "model_build_ms": round6(model_build_ms),
        "context_ms": round6(context_ms),
        "model_setup_ms_excluded": round6(model_setup_ms),
        "verifier_context_bytes_external": verifier_context_bytes,
        "verifier_context_sha256": verifier_context_sha256,
        "selected_materialization_ms": round6(selected_materialization_ms),
        "request_specific_setup_ms": round6(request_specific_setup_ms),
        "verifier_route_derivation_ms": round6(verifier_route_derivation_ms),
        "verifier_selected_materialization_ms": round6(verifier_selected_materialization_ms),
        "verifier_request_setup_ms": round6(verifier_request_setup_ms),
        "inference_ms": round6(inference_ms),
        "prove_ms": round6(prove_ms),
        "serialization_ms": round6(serialization_ms),
        "online_prover_ms": round6(online_prover_ms),
        "online_prover_ms_per_token": round6(online_prover_ms / args.tokens as f64),
        "prover_returned_io_binding_ms": round6(public_io_binding_ms),
        "public_io_binding_ms": round6(independent_public_io_binding_ms),
        "verifier_ms": round6(verifier_ms),
        "verifier_boundary_ms": round6(verifier_boundary_ms),
        "verifier_process_wall_ms": round6(verifier_process_wall_ms),
        "prover_side_verifier_ms": round6(prover_side_verifier_ms),
        "receipt_bytes": proof_bytes,
        "receipt_bytes_kind": "rmp_serde_msgpack_named",
        "public_io_bytes": public_io_bytes,
        "total_transmitted_bytes": total_transmitted_bytes,
        "total_transmitted_bytes_kind": "rmp_serde_named_tuple_proof_plus_public_io",
        "public_io_transport_scope": "DeepProve API container; verifier-derived operands may be reconstructed locally instead of transmitted",
        "native_activated_ms": round6(native_activated_ms),
        "online_to_native_ratio": round6(online_prover_ms / native_activated_ms),
        "honest_verified": true,
        "public_io_independently_bound": true,
        "independent_verifier_context_deserialized": true,
        "semantic_comparability": "same deterministic Stage A tensors and public router-to-output semantics; selected weights and route-major inputs are verifier-derived public operands under a reusable route-independent verifier context",
    }))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{VerifierDisposition, contain_verifier_call};

    #[test]
    fn verifier_boundary_preserves_acceptance_and_rejection() {
        assert_eq!(
            contain_verifier_call(|| Ok::<(), &str>(())),
            VerifierDisposition::Accepted
        );
        assert_eq!(
            contain_verifier_call(|| Err::<(), _>("malformed proof")),
            VerifierDisposition::Rejected("malformed proof".to_owned())
        );
    }

    #[test]
    fn verifier_boundary_contains_panics() {
        assert_eq!(
            contain_verifier_call(|| -> std::result::Result<(), &str> {
                panic!("malformed verifier input")
            }),
            VerifierDisposition::Panicked
        );
    }
}

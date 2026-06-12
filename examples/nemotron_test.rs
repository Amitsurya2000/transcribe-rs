// Standalone Nemotron test harness.
// Usage: cargo run --example nemotron_test --features onnx -- <model_dir> <wav> [lang_id]
use std::path::PathBuf;
use std::time::Instant;

use transcribe_rs::onnx::nemotron::{NemotronModel, NemotronParams, LANG_AUTO};
use transcribe_rs::onnx::Quantization;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| "../nemotron-inspect".to_string()),
    );
    let wav_path = PathBuf::from(
        args.get(2)
            .cloned()
            .unwrap_or_else(|| "samples/test.wav".to_string()),
    );
    let lang_id: i64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(LANG_AUTO);

    println!("model_dir = {:?}", model_dir);
    println!("wav       = {:?}", wav_path);
    println!("lang_id   = {}", lang_id);

    let t0 = Instant::now();
    let mut model = NemotronModel::load(&model_dir, &Quantization::Int4)?;
    println!("loaded in {:.2?}", t0.elapsed());

    let samples = transcribe_rs::audio::read_wav_samples(&wav_path)?;
    println!("samples   = {} ({:.2}s)", samples.len(), samples.len() as f32 / 16000.0);

    let t1 = Instant::now();
    let result = model.transcribe_with(&samples, &NemotronParams { lang_id })?;
    println!("transcribed in {:.2?}", t1.elapsed());
    println!("------------------------------------");
    println!("TEXT: {}", result.text);
    println!("------------------------------------");
    Ok(())
}

use std::path::PathBuf;
use std::time::Instant;
use transcribe_rs::onnx::indic_conformer::{IndicConformerModel, IndicConformerParams};
use transcribe_rs::onnx::Quantization;
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<String>=std::env::args().collect();
    let dir=PathBuf::from(a.get(1).cloned().unwrap_or("../indic-inspect".into()));
    let wav=PathBuf::from(a.get(2).cloned().unwrap_or("samples/test.wav".into()));
    let mut m=IndicConformerModel::load(&dir,&Quantization::Int8)?;
    let s=transcribe_rs::audio::read_wav_samples(&wav)?;
    println!("samples={} ({:.1}s)",s.len(),s.len() as f32/16000.0);
    let t=Instant::now();
    let r=m.transcribe_with(&s,&IndicConformerParams::default())?;
    println!("transcribed in {:.2?}",t.elapsed());
    println!("TEXT: {}",r.text);
    Ok(())
}

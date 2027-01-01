use flate2::{Compression, write::GzEncoder};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub(super) struct TrajectorySink(GzEncoder<BufWriter<File>>);

impl TrajectorySink {
    pub(super) fn write_json(&mut self, record: serde_json::Value) -> Result<(), String> {
        let mut bytes = serde_json::to_vec(&record).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        self.0.write_all(&bytes).map_err(|e| e.to_string())
    }
}

pub(super) fn file_game(
    output: &Path,
    seed: i64,
    work: impl FnOnce(&mut TrajectorySink) -> Result<(), String>,
) -> Result<(), String> {
    let path = output.join(format!("{seed}.jsonl.gz"));
    let temp = output.join(format!("{seed}.staging.gz"));
    if path.exists() {
        return Err(format!("graph shard already exists at {}", path.display()));
    }
    let file = File::create_new(&temp).map_err(|e| e.to_string())?;
    let result = (|| {
        let mut sink = TrajectorySink(GzEncoder::new(BufWriter::new(file), Compression::fast()));
        work(&mut sink)?;
        sink.0
            .finish()
            .and_then(|mut file| file.flush())
            .map_err(|e| e.to_string())?;
        fs::rename(&temp, path).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

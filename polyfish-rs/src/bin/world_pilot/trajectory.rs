use flate2::Compression;
use flate2::write::GzEncoder;
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;

enum Output {
    Plain(BufWriter<File>),
    Gzip(GzEncoder<BufWriter<File>>),
}

pub(super) struct TrajectorySink(Mutex<Option<Output>>);

impl TrajectorySink {
    pub(super) fn discard() -> Self {
        Self(Mutex::new(None))
    }

    pub(super) fn create(path: &str) -> Result<Self, String> {
        let file = File::create_new(path).map_err(|e| e.to_string())?;
        let writer = BufWriter::new(file);
        let output = if path.ends_with(".gz") {
            Output::Gzip(GzEncoder::new(writer, Compression::fast()))
        } else {
            Output::Plain(writer)
        };
        Ok(Self(Mutex::new(Some(output))))
    }

    pub(super) fn write<T: Serialize>(&self, record: &T) -> Result<(), String> {
        let mut bytes = serde_json::to_vec(record).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let mut output = self.0.lock().unwrap();
        match output
            .as_mut()
            .ok_or("trajectory stream already finished")?
        {
            Output::Plain(writer) => writer.write_all(&bytes),
            Output::Gzip(writer) => writer.write_all(&bytes),
        }
        .map_err(|e| e.to_string())
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        let mut output = self.0.lock().unwrap();
        match output.take() {
            None => Ok(()),
            Some(Output::Plain(mut writer)) => writer.flush(),
            Some(Output::Gzip(writer)) => writer.finish().and_then(|mut file| file.flush()),
        }
        .map_err(|e| e.to_string())
    }
}

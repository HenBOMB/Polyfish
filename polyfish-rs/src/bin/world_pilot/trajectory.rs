use flate2::Compression;
use flate2::write::GzEncoder;
use serde::Serialize;
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::AddAssign;
use std::sync::Mutex;
use std::time::{Duration, Instant};

enum Output {
    Plain(BufWriter<File>),
    Gzip(GzEncoder<BufWriter<File>>),
}

#[derive(Clone, Copy, Default)]
pub(super) struct TrajectoryTiming {
    records: u64,
    jsonl_bytes: u64,
    open: Duration,
    serialize: Duration,
    write: Duration,
    finalize: Duration,
    publish: Duration,
}

impl AddAssign for TrajectoryTiming {
    fn add_assign(&mut self, other: Self) {
        self.records += other.records;
        self.jsonl_bytes += other.jsonl_bytes;
        self.open += other.open;
        self.serialize += other.serialize;
        self.write += other.write;
        self.finalize += other.finalize;
        self.publish += other.publish;
    }
}

impl TrajectoryTiming {
    pub(super) fn report(self) -> Value {
        json!({
            "records": self.records,
            "uncompressed_jsonl_bytes": self.jsonl_bytes,
            "open_worker_seconds": self.open.as_secs_f64(),
            "serialization_worker_seconds": self.serialize.as_secs_f64(),
            "compression_and_write_worker_seconds": self.write.as_secs_f64(),
            "finalize_worker_seconds": self.finalize.as_secs_f64(),
            "publish_worker_seconds": self.publish.as_secs_f64(),
            "total_worker_seconds": (self.open + self.serialize + self.write + self.finalize
                + self.publish).as_secs_f64(),
        })
    }
}

#[derive(Default)]
struct SinkState {
    output: Option<Output>,
    timing: TrajectoryTiming,
}

pub(super) struct TrajectorySink(Mutex<SinkState>);

impl TrajectorySink {
    pub(super) fn discard() -> Self {
        Self(Mutex::default())
    }

    pub(super) fn create(path: &str) -> Result<Self, String> {
        let started = Instant::now();
        let file = File::create_new(path).map_err(|e| e.to_string())?;
        let writer = BufWriter::new(file);
        let output = if path.ends_with(".gz") {
            Output::Gzip(GzEncoder::new(writer, Compression::fast()))
        } else {
            Output::Plain(writer)
        };
        Ok(Self(Mutex::new(SinkState {
            output: Some(output),
            timing: TrajectoryTiming {
                open: started.elapsed(),
                ..TrajectoryTiming::default()
            },
        })))
    }

    pub(super) fn write<T: Serialize>(&self, record: &T) -> Result<(), String> {
        self.write_timed(record, Instant::now())
    }

    pub(super) fn write_json(&self, record: impl FnOnce() -> Value) -> Result<(), String> {
        let started = Instant::now();
        self.write_timed(&record(), started)
    }

    fn write_timed<T: Serialize>(&self, record: &T, started: Instant) -> Result<(), String> {
        let mut bytes = serde_json::to_vec(record).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let serialize = started.elapsed();
        let started = Instant::now();
        let mut state = self.0.lock().unwrap();
        match state
            .output
            .as_mut()
            .ok_or("trajectory stream already finished")?
        {
            Output::Plain(writer) => writer.write_all(&bytes),
            Output::Gzip(writer) => writer.write_all(&bytes),
        }
        .map_err(|e| e.to_string())?;
        state.timing.records += 1;
        state.timing.jsonl_bytes += bytes.len() as u64;
        state.timing.serialize += serialize;
        state.timing.write += started.elapsed();
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        let started = Instant::now();
        let mut state = self.0.lock().unwrap();
        match state.output.take() {
            None => Ok(()),
            Some(Output::Plain(mut writer)) => writer.flush(),
            Some(Output::Gzip(writer)) => writer.finish().and_then(|mut file| file.flush()),
        }
        .map_err(|e| e.to_string())?;
        state.timing.finalize += started.elapsed();
        Ok(())
    }

    pub(super) fn timing(&self, publish: Duration) -> TrajectoryTiming {
        TrajectoryTiming {
            publish,
            ..self.0.lock().unwrap().timing
        }
    }
}

use super::*;
use polars::io::parquet::metadata::FileMetadataRef;
use std::ops::Range;

/// Position counts refer to the entire training split, before evaluator selection.
pub struct TrainingStream {
    files: Vec<(u32, PathBuf, Range<usize>)>,
    pub count: usize,
}

impl Dataset {
    pub fn training_stream(&self, start: usize, count: Option<usize>) -> Result<TrainingStream> {
        let files = self
            .files()?
            .lazy()
            .filter(col("split").eq(lit("train")))
            .collect()?;
        let rows = files.column("rows")?.i64()?;
        let total = rows.sum().unwrap_or(0) as usize;
        let count = count.unwrap_or(total.saturating_sub(start));
        ensure!(
            start < total && count > 0 && count <= total - start,
            "invalid training range: start {start}, count {count}, available {total}"
        );
        let pieces = files.column("piece_count")?.i64()?.no_null_iter();
        // Allocate both endpoints proportionally from the remaining rows. Each
        // boundary is monotonic, so adjoining runs neither repeat nor skip rows.
        let mut left = total;
        let mut from = start;
        let mut to = start + count;
        let mut paths = Vec::new();
        for (pieces, n) in pieces.zip(rows.no_null_iter()) {
            let n = n as usize;
            let share = |x: usize| (x as u128 * n as u128 / left as u128) as usize;
            let range = share(from)..share(to);
            from -= range.start;
            to -= range.end;
            left -= n;
            if !range.is_empty() {
                paths.push((
                    pieces as u32,
                    self.parquet
                        .join(format!("piece_count={pieces}/train.parquet")),
                    range,
                ));
            }
        }
        Ok(TrainingStream {
            files: paths,
            count,
        })
    }
}

impl TrainingStream {
    pub const WINDOW: usize = 4_000_000;

    pub fn windows(
        &self,
        ids: &[EvaluatorId],
    ) -> Result<impl ExactSizeIterator<Item = Result<Vec<Sample>>> + use<>> {
        let targets = Targets::from_batch(ids);
        let mut readers = Vec::new();
        for (pieces, path, range) in &self.files {
            let Some(material) = targets.partition_filter(*pieces) else {
                continue;
            };
            let mut file =
                fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let metadata = ParquetReader::new(&mut file).get_metadata()?.clone();
            ensure!(
                metadata.num_rows >= range.end,
                "incomplete {}",
                path.display()
            );
            readers.push(Cursor {
                file,
                metadata,
                range: range.clone(),
                next: range.start,
                buffer: DataFrame::empty(),
                material,
            });
        }
        let windows = self.count.div_ceil(Self::WINDOW);
        Ok((0..windows).map(move |step| {
            let mut samples = Vec::new();
            for reader in &mut readers {
                let end = reader.range.start + reader.range.len() * (step + 1) / windows;
                reader.read_until(end, &mut samples)?;
            }
            Ok(samples)
        }))
    }
}

// Keep one bounded Polars buffer per active piece count. Small partitions
// can serve many shuffle windows from a single Parquet read.
struct Cursor {
    file: fs::File,
    metadata: FileMetadataRef,
    range: Range<usize>,
    next: usize,
    buffer: DataFrame,
    material: Expr,
}

impl Cursor {
    fn read_until(&mut self, end: usize, out: &mut Vec<Sample>) -> Result<()> {
        while self.next < end {
            if self.buffer.height() == 0 {
                let n = (self.range.end - self.next).min(262_144);
                let mut reader =
                    ParquetReader::new(&mut self.file).with_slice(Some((self.next, n)));
                reader.set_metadata(self.metadata.clone());
                self.buffer = reader.finish()?;
                ensure!(self.buffer.height() == n, "short Parquet training read");
            }
            let n = (end - self.next).min(self.buffer.height());
            let (head, tail) = self.buffer.split_at(n as i64);
            self.buffer = tail;
            self.next += n;
            let data = pack(head.lazy().filter(self.material.clone()).collect()?)?;
            out.extend(positions(&data)?.map(|p| p.sample()));
        }
        Ok(())
    }
}

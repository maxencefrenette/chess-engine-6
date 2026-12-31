//! Standalone data files used by the validation experiments.
use super::*;

pub fn save(path: &Path, data: &mut DataFrame) -> Result<()> {
    let mut out = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    ParquetWriter::new(&mut out).finish(data)?;
    out.persist(path)?;
    Ok(())
}

pub fn key(s: &Sample) -> ([u64; 4], bool) {
    let b = s.board;
    (
        [
            b.white,
            b.pawns | b.bishops | b.queens,
            b.knights | b.bishops | b.kings,
            b.rooks | b.queens | b.kings,
        ],
        s.white_to_move,
    )
}

pub fn frame(rows: impl ExactSizeIterator<Item = Sample>) -> Result<DataFrame> {
    let mut masks = std::array::from_fn::<_, 4, _>(|_| Vec::with_capacity(rows.len()));
    let mut turn = Vec::with_capacity(rows.len());
    let mut score = Vec::with_capacity(rows.len());
    let mut units = Vec::with_capacity(rows.len());
    for s in rows {
        let (bits, white) = key(&s);
        for (dest, mask) in masks.iter_mut().zip(bits) {
            dest.push(mask);
        }
        turn.push(white);
        score.push(s.search_cp);
        units.push(s.units_per_pawn);
    }
    let [white, low, mid, high] = masks;
    Ok(
        df!("white"=>white, "low"=>low, "mid"=>mid, "high"=>high, "white_to_move"=>turn, "search_cp"=>score, "units_per_pawn"=>units)?,
    )
}

pub fn read(path: &Path) -> Result<DataFrame> {
    let mut data = ParquetReader::new(fs::File::open(path)?).finish()?;
    data.rechunk_mut();
    Ok(data)
}

/// Read projected columns from a downloaded prefix using the original footer.
pub fn read_prefix(
    prefix: &Path,
    footer: &Path,
    fields: Vec<String>,
    rows: usize,
) -> Result<DataFrame> {
    let metadata = ParquetReader::new(fs::File::open(footer)?)
        .get_metadata()?
        .clone();
    let mut reader = ParquetReader::new(fs::File::open(prefix)?)
        .with_slice(Some((0, rows)))
        .with_columns(Some(fields));
    reader.set_metadata(metadata);
    Ok(reader.finish()?)
}

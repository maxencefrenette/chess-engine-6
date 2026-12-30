use super::*;
use chess_dataset::{Split, parquet::read};
use polars::prelude::{col, lit};
use sfbinpack::{
    CompressedTrainingDataEntryWriter, TrainingDataEntry,
    chess::{
        coords::Square,
        r#move::{Move, MoveType},
        piece::Piece,
        position::Position,
    },
};

fn fixture() -> Result<Vec<u8>> {
    let mv = |a, b| {
        Move::new(
            Square::from_string(a).unwrap(),
            Square::from_string(b).unwrap(),
            MoveType::Normal,
            Piece::NONE,
        )
    };
    let first = TrainingDataEntry {
        pos: Position::from_fen("7k/8/8/8/8/P1n5/1B6/K7 w - - 0 1").unwrap(),
        mv: mv("b2", "c3"),
        score: -123,
        ply: 0,
        result: 0,
    };
    let reply = TrainingDataEntry {
        pos: first.pos.after_move(first.mv),
        mv: mv("h8", "g8"),
        score: 456,
        ply: 1,
        result: 0,
    };
    let mut bytes = vec![];
    {
        let mut writer = CompressedTrainingDataEntryWriter::new(&mut bytes)?;
        writer.write_entry(&first)?;
        writer.write_entry(&reply)?;
    }
    Ok(bytes.repeat(11))
}

#[test]
fn capture_crosses_families_without_changing_sequence_or_split() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let bytes = fixture()?;
    fs::write(&input, &bytes)?;
    convert(&input, &output)?;
    assert_eq!(fs::read(&input)?, bytes);
    let mut occurrences = [0; 11];
    read(&output, 11, lit(true), |id, p| {
        let b = p.board;
        assert_eq!(b.kings, 1 << 63 | 1);
        assert_eq!(b.pawns, 1 << 16);
        assert_eq!(b.white, b.bishops | b.pawns | 1);
        assert_eq!(b.black, 1 << 63 | b.knights);
        if p.white_to_move {
            assert_eq!((b.bishops, b.knights, p.score), (1 << 9, 1 << 18, -123));
        } else {
            assert_eq!((b.bishops, b.knights, p.score), (1 << 18, 0, 456));
        }
        occurrences[id - 1] += 1;
    })?;
    assert_eq!(occurrences, [2; 11]);
    check_window(&output)?;
    let mut rows = 0;
    read(&output, 10, lit(true), |id, p| {
        assert!(id <= 10);
        let sample = p.sample();
        assert_eq!(sample.search_cp > 0, !sample.white_to_move);
        rows += 1;
    })?;
    assert_eq!(rows, 20);
    assert!(read(&output, 12, lit(true), |_, _| {}).is_err());
    let mut matches = vec![];
    read(
        &output,
        10,
        col("family")
            .eq(lit("bvn"))
            .and(col("sequence_id").gt_eq(lit(9i64))),
        |id, p| {
            matches.push((id, Split::for_sequence(id), p.score));
        },
    )?;
    assert_eq!(
        matches,
        [(9, Split::Training, -123), (10, Split::Validation, -123)]
    );
    Ok(())
}

#[test]
fn resume_checks_source_and_completeness() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let mut bytes = fixture()?;
    fs::write(&input, &bytes)?;
    convert(&input, &output)?;
    let index = fs::read(output.join("_index"))?;
    fs::remove_file(output.join("_index"))?;
    fs::remove_dir_all(output.join("block=00001"))?;
    convert(&input, &output)?;
    assert_eq!(fs::read(output.join("_index"))?, index);
    let another = tmp.path().join("other.binpack");
    fs::write(&another, &bytes)?;
    assert!(convert(&another, &output).is_err());
    fs::remove_dir_all(output.join("block=00000/family=bvn"))?;
    assert!(convert(&input, &output).is_err());
    assert!(read(&output, 11, lit(true), |_, _| {}).is_err());
    // The missing BvN file is first in the index. Even schema inference
    // must leave it alone when the scan only needs the BvK positions.
    let mut replies = 0;
    read(&output, 11, col("family").eq(lit("other02-08")), |_, p| {
        assert_eq!(p.score, 456);
        replies += 1;
    })?;
    assert_eq!(replies, 11);
    bytes.pop();
    fs::write(&another, &bytes)?;
    assert!(convert(&another, &tmp.path().join("bad")).is_err());
    Ok(())
}

fn check_window(root: &std::path::Path) -> Result<()> {
    use chess_dataset::{
        Targets,
        parquet::{Config, Dataset, MaeConfig},
    };
    let mut config = Config {
        dataset: Dataset {
            parquet: root.into(),
            sequences: 2,
            offset: 8,
            validation_only: false,
        },
        mae: MaeConfig { limit_cp: 300 },
    };
    let splits = |config: &Config| -> Result<Vec<Split>> {
        let mut rows = Vec::new();
        config.for_each_sample(&Targets::default(), |_, split, _| rows.push(split))?;
        Ok(rows)
    };
    let rows = splits(&config)?;
    assert_eq!(rows.len(), 4);
    assert_eq!(rows.iter().filter(|&&s| s == Split::Training).count(), 2);
    config.dataset.validation_only = true;
    assert_eq!(splits(&config)?, [Split::Validation; 2]);
    config.dataset.offset = 10;
    assert!(splits(&config).is_err());
    config.dataset.offset = usize::MAX;
    assert!(splits(&config).is_err());
    Ok(())
}

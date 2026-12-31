use super::*;
use chess_dataset::{
    Targets,
    parquet::{Config as Scan, Dataset, WdlConfig},
};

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
    Ok(bytes.repeat(14))
}

fn config(root: &Path, train_positions: usize, test_positions: usize) -> Scan {
    Scan {
        dataset: Dataset {
            parquet: root.into(),
            binpack: Default::default(),
            train_positions,
            test_positions,
            validation_only: false,
        },
        wdl: WdlConfig { limit_cp: 300 },
    }
}

fn counts(config: &Scan) -> Result<[usize; 2]> {
    let mut rows = [0; 2];
    config.for_each_batch(&Targets::default(), |data| {
        for test in data.column("validation")?.bool()?.no_null_iter() {
            rows[test as usize] += 1;
        }
        Ok(())
    })?;
    Ok(rows)
}

#[test]
fn capture_crosses_partitions_without_changing_split() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let bytes = fixture()?;
    fs::write(&input, &bytes)?;
    convert(&input, &output, usize::MAX)?;
    assert_eq!(fs::read(&input)?, bytes);
    let config = config(&output, 26, 2);
    let mut rows = [[0; 2]; 2];
    config.for_each_batch(&Targets::default(), |data| {
        let split = data.column("validation")?.bool()?.no_null_iter();
        for (test, sample) in split.zip(chess_eval::samples(&data)?) {
            let b = sample.board;
            assert_eq!(b.kings, 1 << 63 | 1);
            assert_eq!(b.pawns, 1 << 16);
            assert_eq!(b.white, b.bishops | b.pawns | 1);
            assert_eq!(b.black, 1 << 63 | b.knights);
            if sample.white_to_move {
                assert_eq!((b.bishops, b.knights), (1 << 9, 1 << 18));
            } else {
                assert_eq!((b.bishops, b.knights), (1 << 18, 0));
            }
            assert_eq!(sample.search_cp > 0, !sample.white_to_move);
            rows[test as usize][sample.white_to_move as usize] += 1;
        }
        Ok(())
    })?;
    assert_eq!(rows, [[13, 13], [1, 1]]);
    Ok(())
}

#[test]
fn targeted_scan_skips_unrelated_piece_counts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    fs::write(&input, fixture()?)?;
    convert(&input, &output, usize::MAX)?;
    fs::remove_dir_all(output.join("piece_count=4"))?;

    let targets = Targets::exact(vec![Targets::source("KBPvKN")?]);
    let mut rows = [0; 2];
    config(&output, 26, 2).for_each_batch(&targets, |data| {
        for test in data.column("validation")?.bool()?.no_null_iter() {
            rows[test as usize] += 1;
        }
        Ok(())
    })?;
    assert_eq!(rows, [13, 1]);
    Ok(())
}

#[test]
fn limit_and_sampling_keep_the_requested_splits() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    fs::write(&input, fixture()?)?;
    convert(&input, &output, 25)?;
    // Cap ends halfway through sequence 13, so both of its rows are excluded.
    assert_eq!(counts(&config(&output, 22, 2))?, [22, 2]);
    assert!(counts(&config(&output, 23, 2)).is_err());
    assert!(counts(&config(&output, 22, 3)).is_err());
    assert_eq!(counts(&config(&output, 7, 1))?, [7, 1]);
    assert!(convert(&input, &output, 30).is_err());
    Ok(())
}

#[test]
fn conversion_publishes_complete_files_and_protects_existing_data() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let mut bytes = fixture()?.repeat(3);
    fs::write(&input, &bytes)?;
    convert(&input, &output, usize::MAX)?;
    let mut config = config(&output, 76, 8);
    assert_eq!(counts(&config)?, [76, 8]);
    assert!(convert(&input, &output, usize::MAX).is_err());
    fs::remove_file(output.join("piece_count=5/train.parquet"))?;
    assert!(counts(&config).is_err());
    config.dataset.validation_only = true;
    assert_eq!(counts(&config)?, [0, 8]);
    let another = tmp.path().join("other.binpack");
    bytes.pop();
    fs::write(&another, &bytes)?;
    assert!(convert(&another, &tmp.path().join("bad"), usize::MAX).is_err());
    assert!(!tmp.path().join("bad").exists());
    Ok(())
}

#[test]
fn full_board_round_trips_through_six_planes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let entry = TrainingDataEntry {
        pos: Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .unwrap(),
        mv: Move::new(
            Square::from_string("e2").unwrap(),
            Square::from_string("e4").unwrap(),
            MoveType::Normal,
            Piece::NONE,
        ),
        score: 12,
        ply: 0,
        result: 0,
    };
    {
        let mut writer = CompressedTrainingDataEntryWriter::new(File::create(&input)?)?;
        writer.write_entry(&entry)?;
    }
    let bytes = fs::read(&input)?;
    fs::write(&input, bytes.repeat(10))?;
    convert(&input, &output, usize::MAX)?;
    let mut seen = 0;
    let mut config = config(&output, 1, 1);
    config.dataset.validation_only = true;
    config.for_each_batch(&Targets::default(), |data| {
        let (b, _) = chess_eval::boards(&data)?.next().unwrap();
        assert_eq!((b.white, b.black), (0xffff, 0xffff << 48));
        assert_eq!(b.pawns, 0x00ff_0000_0000_ff00);
        for (actual, mask) in [
            (b.knights, 0x42),
            (b.bishops, 0x24),
            (b.rooks, 0x81),
            (b.queens, 0x08),
            (b.kings, 0x10),
        ] {
            assert_eq!(actual, mask | (mask << 56));
        }
        seen += data.height();
        Ok(())
    })?;
    assert_eq!(seen, 1);
    Ok(())
}

#[test]
fn streaming_excludes_complete_validation_games_across_windows() -> Result<()> {
    use chess_dataset::binpack::training_windows;
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    fs::write(&input, fixture()?.repeat(2))?;
    let sizes = training_windows(&input, 0, 0, 28, &[])?
        .map(|w| w.map(|rows| rows.len()))
        .collect::<Result<Vec<_>>>()?;
    // 28 two-ply games. Games 10 and 20 belong to validation.
    assert_eq!(sizes, [22, 22, 8]);
    // Only the first position in each fixture has five pieces.
    let batch = [Targets::source("KBPvKN")?];
    let sizes = training_windows(&input, 0, 0, 28, &batch)?
        .map(|w| w.map(|rows| rows.len()))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(sizes, [11, 11, 4]);
    // The four-piece position has a bishop, the five-piece position
    // has both minors. Each class is wanted at the other piece count.
    let wrong_counts = [
        chess_eval::EvaluatorId::MinorDuel,
        Targets::source("KBPvKP")?,
    ];
    assert!(
        training_windows(&input, 0, 0, 28, &wrong_counts)?
            .next()
            .unwrap()?
            .is_empty()
    );
    let rooks = [Targets::source("KRPvKR")?];
    assert!(
        training_windows(&input, 0, 0, 28, &rooks)?
            .next()
            .unwrap()?
            .is_empty()
    );
    assert_eq!(
        training_windows(&input, 0, 0, 10, &[])?
            .next()
            .unwrap()?
            .len(),
        18
    );
    assert!(training_windows(&input, 0, 0, 29, &[]).is_err());
    assert!(training_windows(&input, 12, 0, 8, &[]).is_err());
    // Resume immediately before game 13. Game 20 must still be excluded.
    assert_eq!(
        training_windows(&input, 12, 12, 8, &[])?
            .next()
            .unwrap()?
            .len(),
        14
    );
    Ok(())
}

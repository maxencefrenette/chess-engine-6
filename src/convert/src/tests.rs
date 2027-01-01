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
    Ok(sequence(-123)?.repeat(14))
}

fn sequence(score: i16) -> Result<Vec<u8>> {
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
        score,
        ply: 0,
        result: 0,
    };
    let reply = TrainingDataEntry {
        pos: first.pos.after_move(first.mv),
        mv: mv("h8", "g8"),
        score: -score,
        ply: 1,
        result: 0,
    };
    let mut bytes = vec![];
    {
        let mut writer = CompressedTrainingDataEntryWriter::new(&mut bytes)?;
        writer.write_entry(&first)?;
        writer.write_entry(&reply)?;
    }
    Ok(bytes)
}

fn config(root: &Path, train_positions: usize, test_positions: usize) -> Scan {
    Scan {
        dataset: Dataset {
            parquet: root.into(),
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

    fs::remove_file(output.join("piece_count=5/test.parquet"))?;
    let frames = config(&output, 26, 2).training_frames(&targets, 26)?;
    let frame = &frames[Targets::source("KBPvKN")?.index()];
    assert_eq!(frame.height(), 13);
    assert!(frame.column("validation").is_err());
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
fn gpu_windows_resume_without_reading_other_partitions_or_test_rows() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("test.binpack");
    let output = tmp.path().join("out");
    let mut data = Vec::new();
    for i in 1..=30 {
        data.extend(sequence(i)?);
    }
    fs::write(&input, data)?;
    convert(&input, &output, usize::MAX)?;
    fs::remove_file(input)?;
    for n in [4, 5] {
        fs::remove_file(output.join(format!("piece_count={n}/test.parquet")))?;
    }
    let dataset = config(&output, 1, 1).dataset;
    let read = |start, count, ids: &[chess_eval::EvaluatorId], stride| -> Result<Vec<_>> {
        let stream = dataset.training_stream(start, count)?;
        let mut rows = Vec::new();
        for window in stream.windows(ids, stride)? {
            rows.extend(window?.into_iter().map(|s| (s.white_to_move, s.search_cp)));
        }
        Ok(rows)
    };
    let all = read(0, None, &[], 1)?;
    assert_eq!(all.len(), 54);
    for stride in [1, 2, 4, 29] {
        // Each of the 27 training sequences contributes one row to each partition.
        let mut expected = all
            .chunks_exact(27)
            .flat_map(|rows| rows.iter().step_by(stride).copied())
            .collect::<Vec<_>>();
        assert_eq!(read(0, None, &[], stride)?, expected);
        let mut resumed = read(0, Some(17), &[], stride)?;
        resumed.extend(read(17, None, &[], stride)?);
        resumed.sort();
        expected.sort();
        assert_eq!(resumed, expected);
    }
    assert!(read(0, None, &[], 0).is_err());
    assert!(dataset.training_stream(0, Some(55)).is_err());
    assert!(dataset.training_stream(54, None).is_err());
    assert!(dataset.training_stream(1, Some(0)).is_err());
    fs::remove_dir_all(output.join("piece_count=4"))?;
    let selected = read(0, None, &[Targets::source("KBPvKN")?], 4)?;
    assert_eq!(
        selected,
        all.into_iter()
            .filter(|(white, _)| *white)
            .step_by(4)
            .collect::<Vec<_>>()
    );
    assert!(read(0, None, &[Targets::source("KBPvKP")?], 1)?.is_empty());
    Ok(())
}

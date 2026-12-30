use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;

fn sequence(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            b"ACGT"[(state & 3) as usize]
        })
        .collect()
}

fn canonical_kmers(records: &[&[u8]], k: usize) -> HashSet<u64> {
    records
        .iter()
        .flat_map(|seq| seq.windows(k))
        .map(|window| {
            let code = |base| match base {
                b'A' => 0_u64,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                _ => panic!("unexpected base"),
            };
            let forward = window.iter().fold(0, |v, &base| (v << 2) | code(base));
            let reverse = window
                .iter()
                .rev()
                .fold(0, |v, &base| (v << 2) | (3 - code(base)));
            forward.min(reverse)
        })
        .collect()
}

fn write_fasta(path: &Path, records: &[&[u8]]) {
    let mut text = String::new();
    for (i, record) in records.iter().enumerate() {
        text.push_str(&format!(
            ">record{i}\n{}\n",
            std::str::from_utf8(record).unwrap()
        ));
    }
    fs::write(path, text).unwrap();
}

fn records(seq: &[u8]) -> [&[u8]; 2] {
    [&seq[..25_000], &seq[25_000..]]
}

#[test]
fn compares_multirecord_genomes_against_exact_canonical_kmers() {
    let dir = tempfile::tempdir().unwrap();
    let query = sequence(0x1234_5678, 50_000);
    let mut mutated = query.clone();
    for base in mutated.iter_mut().step_by(100) {
        *base = match *base {
            b'A' => b'C',
            b'C' => b'G',
            b'G' => b'T',
            _ => b'A',
        };
    }
    let unrelated = sequence(0x8765_4321, 50_000);
    let query_path = dir.path().join("query.fna");
    let references = [
        ("identical.fna", &query),
        ("mutated.fna", &mutated),
        ("unrelated.fna", &unrelated),
    ];
    write_fasta(&query_path, &records(&query));
    for (name, seq) in &references {
        write_fasta(&dir.path().join(name), &records(seq));
    }
    let query_list = dir.path().join("queries.txt");
    let reference_list = dir.path().join("references.txt");
    fs::write(&query_list, format!("{}\n", query_path.display())).unwrap();
    fs::write(
        &reference_list,
        references
            .iter()
            .map(|(name, _)| format!("{}\n", dir.path().join(name).display()))
            .collect::<String>(),
    )
    .unwrap();
    let query_kmers = canonical_kmers(&records(&query), 16);
    for threads in ["1", "4"] {
        let output = dir.path().join(format!("results-{threads}.tsv"));
        let result = Command::new(env!("CARGO_BIN_EXE_hypermash"))
            .args(["-q"])
            .arg(&query_list)
            .args(["-r"])
            .arg(&reference_list)
            .args(["-k", "16", "-t", threads, "-o"])
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let data = fs::read_to_string(output).unwrap();
        let lines: Vec<_> = data.lines().skip(1).collect();
        assert_eq!(lines.len(), references.len());
        for (name, seq) in &references {
            let line = lines
                .iter()
                .find(|line| line.split('\t').nth(1).unwrap().ends_with(name))
                .unwrap();
            let measured: f64 = line.split('\t').nth(2).unwrap().parse().unwrap();
            let ref_kmers = canonical_kmers(&records(seq), 16);
            let jaccard = query_kmers.intersection(&ref_kmers).count() as f64
                / query_kmers.union(&ref_kmers).count() as f64;
            let expected = 1.0 - (2.0 * jaccard / (1.0 + jaccard)).powf(1.0 / 16.0);
            // Mash distance amplifies tiny sampling errors when Jaccard is
            // close to zero. Check similarity directly for those pairs.
            let transformed = (1.0 - measured).powi(16);
            let estimated_jaccard = transformed / (2.0 - transformed);
            assert!(
                (estimated_jaccard - jaccard).abs() < 0.01,
                "{name}: estimated Jaccard={estimated_jaccard}, exact={jaccard}"
            );
            if jaccard >= 0.01 {
                assert!(
                    (measured - expected).abs() < 0.015,
                    "{name}: estimated distance={measured}, exact={expected}"
                );
            }
        }
    }
}

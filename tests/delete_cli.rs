use std::fs;
use std::path::Path;
use std::process::Command;

use gsearch::utils::idsketch::{Id, ItemDict, SeqDict};
use hnsw_rs::prelude::*;
use serde::{Serialize, de::DeserializeOwned};
use tempfile::TempDir;

fn fixture<T>(vectors: Vec<Vec<T>>) -> TempDir
where
    T: bytemuck::Pod
        + Clone
        + Copy
        + Send
        + Sync
        + Serialize
        + DeserializeOwned
        + std::fmt::Debug
        + 'static,
    DistHamming: Distance<T>,
{
    let dir = tempfile::tempdir().unwrap();
    let h = Hnsw::<T, DistHamming>::new(4, vectors.len(), 16, 24, DistHamming {});
    let mut dict = SeqDict::new(vectors.len());
    for (id, vector) in vectors.iter().enumerate() {
        h.insert_slice((vector, id));
        dict.0.push(ItemDict::new(
            Id::new(&format!("/references/genome-{id}.fna.gz"), "sequence"),
            100,
        ));
    }
    h.file_dump(dir.path(), "hnswdump").unwrap();
    dict.dump(
        dir.path()
            .join("seqdict.json")
            .to_string_lossy()
            .into_owned(),
    )
    .unwrap();
    dir
}

fn gsearch() -> Command {
    Command::new(env!("CARGO_BIN_EXE_gsearch"))
}

fn verify_delete<T>(vectors: Vec<Vec<T>>)
where
    T: bytemuck::Pod
        + Clone
        + Copy
        + Send
        + Sync
        + Serialize
        + DeserializeOwned
        + std::fmt::Debug
        + 'static,
    DistHamming: Distance<T>,
{
    let dir = fixture(vectors);
    let list = dir.path().join("names.txt");
    fs::write(&list, "genome-1.fna.gz\ngenome-3.fna.gz\ngenome-1.fna.gz\n").unwrap();
    let result = gsearch()
        .args(["--nbthreads", "2", "delete", "--hnsw"])
        .arg(dir.path())
        .arg("--delete-list")
        .arg(&list)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let dict = SeqDict::reload_json(&dir.path().join("seqdict.json")).unwrap();
    assert_eq!(dict.get_nb_entries(), 6);
    assert_eq!(dict.get_nb_live_entries(), 4);
    assert!(dict.0[1].is_deleted() && dict.0[3].is_deleted());
    assert!(!dir.path().join(".gsearch-update-txn").exists());
    let mut io = HnswIo::new(dir.path(), "hnswdump");
    let h: Hnsw<T, DistHamming> = io.load_hnsw().unwrap();
    let mut ids: Vec<_> = h
        .get_point_indexation()
        .into_iter()
        .map(|p| p.get_origin_id())
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, [0, 2, 4, 5]);
}

#[test]
fn deletes_and_reloads_multiple_sketch_types() {
    verify_delete((0..6).map(|i| vec![i as u16, (i + 1) as u16]).collect());
    verify_delete((0..6).map(|i| vec![i as u32, (i + 1) as u32]).collect());
    verify_delete((0..6).map(|i| vec![i as u64, (i + 1) as u64]).collect());
    verify_delete((0..6).map(|i| vec![i as f32, (i + 1) as f32]).collect());
    verify_delete((0..6).map(|i| vec![i as f64, (i + 1) as f64]).collect());
}

#[test]
fn invalid_lists_leave_database_unchanged() {
    let dir = fixture((0..6).map(|i| vec![i as u16]).collect());
    let list = dir.path().join("names.txt");
    fs::write(&list, "genome-1.fna.gz\nmissing.fna.gz\n").unwrap();
    let files = ["hnswdump.hnsw.graph", "hnswdump.hnsw.data", "seqdict.json"];
    let before: Vec<_> = files
        .iter()
        .map(|name| fs::read(dir.path().join(name)).unwrap())
        .collect();
    let result = gsearch()
        .args(["delete", "--hnsw"])
        .arg(dir.path())
        .arg("--delete-list")
        .arg(&list)
        .output()
        .unwrap();
    assert!(!result.status.success());
    for (name, contents) in files.iter().zip(before) {
        assert_eq!(fs::read(dir.path().join(name)).unwrap(), contents);
    }
    assert!(!dir.path().join(".gsearch-update-txn").exists());
}

#[test]
fn interrupted_update_blocks_requests_and_recovery_restores_files() {
    let dir = fixture((0..6).map(|i| vec![i as u16]).collect());
    let graph = dir.path().join("hnswdump.hnsw.graph");
    let before = fs::read(&graph).unwrap();
    let transaction = dir.path().join(".gsearch-update-txn");
    fs::create_dir(&transaction).unwrap();
    fs::create_dir(transaction.join("backup")).unwrap();
    fs::rename(&graph, transaction.join("backup/hnswdump.hnsw.graph")).unwrap();
    fs::write(&graph, b"incomplete update").unwrap();
    let request = gsearch()
        .args(["request", "--hnsw"])
        .arg(dir.path())
        .args(["--query"])
        .arg(Path::new("."))
        .args(["--nbanswers", "2"])
        .output()
        .unwrap();
    assert!(!request.status.success());
    assert!(String::from_utf8_lossy(&request.stderr).contains("interrupted or active"));
    let recovered = gsearch()
        .args(["delete", "--hnsw"])
        .arg(dir.path())
        .arg("--recover")
        .output()
        .unwrap();
    assert!(
        recovered.status.success(),
        "{}",
        String::from_utf8_lossy(&recovered.stderr)
    );
    assert_eq!(fs::read(graph).unwrap(), before);
    assert!(!transaction.exists());
}

#[test]
fn add_after_delete_remains_searchable_after_reload() {
    let work = tempfile::tempdir().unwrap();
    let refs = work.path().join("references");
    let database = work.path().join("database");
    let add = work.path().join("add");
    let output = work.path().join("query-output");
    for dir in [&refs, &database, &add, &output] {
        fs::create_dir(dir).unwrap();
    }
    for id in 0..6 {
        let mut x = 0x9e3779b97f4a7c15u64 ^ (id as u64 + 1);
        let sequence: String = (0..4096)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                b"ACGT"[(x & 3) as usize] as char
            })
            .collect();
        fs::write(
            refs.join(format!("genome-{id}.fna")),
            format!(">genome-{id}\n{sequence}\n"),
        )
        .unwrap();
    }
    fs::copy(refs.join("genome-0.fna"), add.join("genome-0.fna")).unwrap();
    let build = gsearch()
        .current_dir(&database)
        .env("RAYON_NUM_THREADS", "8")
        .args(["--pio", "2", "--nbthreads", "2", "tohnsw", "--dir"])
        .arg(&refs)
        .args([
            "--kmer", "8", "--sketch", "128", "--nbng", "4", "--ef", "16", "--algo", "optdens",
            "--block",
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let list = work.path().join("delete.txt");
    fs::write(&list, "genome-0.fna\n").unwrap();
    let deleted = gsearch()
        .args(["delete", "--hnsw"])
        .arg(&database)
        .arg("--delete-list")
        .arg(&list)
        .output()
        .unwrap();
    assert!(
        deleted.status.success(),
        "{}",
        String::from_utf8_lossy(&deleted.stderr)
    );
    let added = gsearch()
        .env("RAYON_NUM_THREADS", "8")
        .args(["--pio", "2", "--nbthreads", "2", "add", "--hnsw"])
        .arg(&database)
        .arg("--new")
        .arg(&add)
        .output()
        .unwrap();
    assert!(
        added.status.success(),
        "{}",
        String::from_utf8_lossy(&added.stderr)
    );
    let dict = SeqDict::reload_json(&database.join("seqdict.json")).unwrap();
    assert_eq!(dict.get_nb_entries(), 7);
    assert_eq!(dict.get_nb_live_entries(), 6);
    assert!(!database.join(".gsearch-update-txn").exists());
    let searched = gsearch()
        .current_dir(&output)
        .env("RAYON_NUM_THREADS", "8")
        .args(["--pio", "2", "--nbthreads", "2", "request", "--hnsw"])
        .arg(&database)
        .arg("--query")
        .arg(&add)
        .args(["--nbanswers", "1"])
        .output()
        .unwrap();
    assert!(
        searched.status.success(),
        "{}",
        String::from_utf8_lossy(&searched.stderr)
    );
    let answers = fs::read_to_string(output.join("gsearch.neighbors.txt")).unwrap();
    assert!(answers.contains("distance:\t0.00000E0"), "{answers}");
    assert!(
        answers.contains(&add.join("genome-0.fna").to_string_lossy().to_string()),
        "{answers}"
    );
}

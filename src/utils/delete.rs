//! Delete genomes from an existing GSearch HNSW database.
//!
//! External HNSW labels are indices into `seqdict.json`. Deleted entries
//! remain as empty reserved slots so existing labels and later additions stay
//! valid. Files are staged and validated before the database is replaced.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use hnsw_rs::prelude::*;
use serde::{Serialize, de::DeserializeOwned};

use super::files::ProcessingState;
use super::idsketch::SeqDict;
use super::parameters::ProcessingParams;
use super::reloadhnsw::{get_hnsw_type, get_hnswio};

const TRANSACTION: &str = ".gsearch-update-txn";
const REQUIRED_FILES: [&str; 3] = ["hnswdump.hnsw.graph", "hnswdump.hnsw.data", "seqdict.json"];

/// Fail closed if an interrupted deletion needs explicit recovery.
pub fn ensure_no_pending_delete(database: &Path) -> Result<()> {
    let transaction = database.join(TRANSACTION);
    ensure!(
        !transaction.exists(),
        "an interrupted or active database update exists at {}; after ensuring no other GSearch process is using this database, run: gsearch delete --hnsw <database> --recover",
        transaction.display()
    );
    Ok(())
}

/// Restore the original files from an interrupted transaction. Do not call
/// while another process is accessing or modifying the database.
pub fn recover_delete(database: &Path) -> Result<()> {
    let root = database.join(TRANSACTION);
    ensure!(
        root.is_dir(),
        "no deletion transaction found at {}",
        root.display()
    );
    ensure!(
        !root.is_symlink(),
        "refusing to recover from a symbolic link"
    );
    rollback(database, &root)?;
    fs::remove_dir_all(&root).with_context(|| format!("removing {}", root.display()))?;
    println!("Recovered the database from the interrupted update transaction");
    Ok(())
}

fn rollback(database: &Path, root: &Path) -> Result<()> {
    let backup = root.join("backup");
    if backup.exists() {
        ensure!(
            backup.is_dir() && !backup.is_symlink(),
            "invalid backup directory {}",
            backup.display()
        );
    }
    for name in REQUIRED_FILES.into_iter().chain([
        "seqdict.csv",
        "parameters.json",
        "processing_state.json",
    ]) {
        let old = backup.join(name);
        if old.exists() {
            ensure!(
                old.is_file() && !old.is_symlink(),
                "invalid backup file {}",
                old.display()
            );
            // rename replaces a regular file on Unix, while leaving the backup
            // intact if it fails. The transaction is retained on failure.
            fs::rename(&old, database.join(name)).with_context(|| format!("restoring {}", name))?;
        }
    }
    Ok(())
}

fn resolve_names(dictionary: &SeqDict, names: &[String]) -> Result<Vec<usize>> {
    let mut by_path: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_basename: HashMap<&str, HashSet<&str>> = HashMap::new();
    for (id, item) in dictionary.0.iter().enumerate() {
        if item.is_deleted() {
            continue;
        }
        let path = item.get_id().get_path().as_str();
        ensure!(
            !path.is_empty(),
            "live dictionary entry {id} has no genome path"
        );
        by_path.entry(path).or_default().push(id);
        let basename = Path::new(path)
            .file_name()
            .and_then(|v| v.to_str())
            .with_context(|| format!("invalid genome path in dictionary: {path:?}"))?;
        by_basename.entry(basename).or_default().insert(path);
    }
    let mut ids = HashSet::new();
    for name in names {
        let resolved_path = if let Some((&path, _)) = by_path.get_key_value(name.as_str()) {
            path
        } else if Path::new(name).components().count() == 1 {
            let paths = by_basename
                .get(name.as_str())
                .with_context(|| format!("genome not found in database: {name}"))?;
            ensure!(
                paths.len() == 1,
                "genome name {name:?} is ambiguous; provide its exact stored path"
            );
            *paths.iter().next().unwrap()
        } else {
            bail!("genome path not found in database: {name}");
        };
        ids.extend(by_path[resolved_path].iter().copied());
    }
    let mut ids: Vec<_> = ids.into_iter().collect();
    ids.sort_unstable();
    Ok(ids)
}

fn read_names(path: &Path) -> Result<Vec<String>> {
    let reader = BufReader::new(
        File::open(path).with_context(|| format!("opening deletion list {}", path.display()))?,
    );
    let mut names = Vec::new();
    for line in reader.lines() {
        let line = line.with_context(|| format!("reading deletion list {}", path.display()))?;
        let name = line.trim();
        if !name.is_empty() {
            names.push(name.to_owned());
        }
    }
    ensure!(!names.is_empty(), "deletion list is empty");
    Ok(names)
}

fn validate_graph<T>(hnsw: &Hnsw<T, DistHamming>, dictionary: &SeqDict) -> Result<()>
where
    T: Clone + Send + Sync,
    DistHamming: Distance<T>,
{
    ensure!(
        hnsw.get_nb_point() == dictionary.get_nb_live_entries(),
        "graph has {} live vectors but dictionary has {} live entries",
        hnsw.get_nb_point(),
        dictionary.get_nb_live_entries()
    );
    let mut seen = HashSet::with_capacity(hnsw.get_nb_point());
    for point in hnsw.get_point_indexation() {
        let id = point.get_origin_id();
        let item = dictionary
            .0
            .get(id)
            .with_context(|| format!("graph ID {id} is outside the sequence dictionary"))?;
        ensure!(
            !item.is_deleted(),
            "graph ID {id} refers to a deleted dictionary entry"
        );
        ensure!(seen.insert(id), "graph has duplicate external ID {id}");
    }
    ensure!(
        seen.len() == hnsw.get_nb_point(),
        "graph point count is inconsistent"
    );
    Ok(())
}

fn write_dictionary(path: &Path, dictionary: &SeqDict) -> Result<()> {
    let mut writer =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    for item in &dictionary.0 {
        serde_json::to_writer(&mut writer, item)?;
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut writer =
        BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    serde_json::to_writer(&mut writer, value)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}

fn stage_delete<T>(
    database: &Path,
    stage: &Path,
    dictionary: &mut SeqDict,
    ids: &[usize],
    beam: Option<usize>,
    degree: usize,
    threads: usize,
) -> Result<()>
where
    T: Clone + Copy + Send + Sync + Serialize + DeserializeOwned + Debug + bytemuck::Pod,
    DistHamming: Distance<T>,
{
    let mut io = get_hnswio(database).map_err(anyhow::Error::msg)?;
    let mut hnsw: Hnsw<T, DistHamming> = io.load_hnsw().context("loading HNSW index")?;
    validate_graph(&hnsw, dictionary)?;
    ensure!(
        ids.len() < hnsw.get_nb_point(),
        "cannot delete every vector: an empty HNSW index cannot currently be saved"
    );
    let beam = beam.unwrap_or_else(|| 2 * usize::from(hnsw.get_max_nb_connection()));
    ensure!(
        beam > 0 && degree > 0,
        "repair beam and repair degree must be positive"
    );
    let start = Instant::now();
    let count = if threads == 0 {
        hnsw.delete_batch_merit(ids, beam, degree)
            .map_err(anyhow::Error::msg)?
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .context("creating Rayon thread pool")?;
        pool.install(|| hnsw.delete_batch_merit(ids, beam, degree))
            .map_err(anyhow::Error::msg)?
    };
    ensure!(
        count == ids.len(),
        "HNSW deleted {count} of {} requested vectors",
        ids.len()
    );
    for &id in ids {
        dictionary.0[id].mark_deleted();
    }
    validate_graph(&hnsw, dictionary)?;
    println!(
        "Deleted {count} genome vectors with MERIT repair in {:.3}s",
        start.elapsed().as_secs_f64()
    );
    let saved = hnsw
        .file_dump(stage, "hnswdump")
        .context("saving repaired HNSW index")?;
    ensure!(saved == "hnswdump", "unexpected HNSW dump name {saved}");
    write_dictionary(&stage.join("seqdict.json"), dictionary)?;
    if database.join("seqdict.csv").is_file() {
        let mut writer = csv::Writer::from_path(stage.join("seqdict.csv"))?;
        for item in &dictionary.0 {
            writer.write_record([item.get_id().get_path()])?;
        }
        writer.flush()?;
    }
    // Do not hold both the old and reloaded graphs in memory at once.
    drop(hnsw);
    drop(io);
    let mut verify_io = get_hnswio(stage).map_err(anyhow::Error::msg)?;
    let verified: Hnsw<T, DistHamming> = verify_io
        .load_hnsw()
        .context("verifying staged HNSW index")?;
    let reloaded = SeqDict::reload_json(&stage.join("seqdict.json")).map_err(anyhow::Error::msg)?;
    validate_graph(&verified, &reloaded).context("validating staged database")?;
    Ok(())
}

// Stage and replace a known set of existing database files. If publication
// fails, restore every backup. If the process is interrupted, the marker and
// backups remain available to `gsearch delete --recover`.
fn transaction<F>(database: &Path, stage_files: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<Vec<&'static str>>,
{
    ensure_no_pending_delete(database)?;
    let root = database.join(TRANSACTION);
    fs::create_dir(&root).with_context(|| format!("creating transaction {}", root.display()))?;
    let stage = root.join("stage");
    let backup = root.join("backup");
    let result = (|| -> Result<()> {
        fs::create_dir(&stage)?;
        fs::create_dir(&backup)?;
        let files = stage_files(&stage)?;
        for name in &files {
            ensure!(
                database.join(name).is_file(),
                "database file is missing: {name}"
            );
            ensure!(
                stage.join(name).is_file(),
                "staged database file is missing: {name}"
            );
        }
        for name in &files {
            fs::rename(database.join(name), backup.join(name))
                .with_context(|| format!("backing up {name}"))?;
        }
        for name in &files {
            fs::rename(stage.join(name), database.join(name))
                .with_context(|| format!("installing {name}"))?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        if let Err(rollback_error) = rollback(database, &root) {
            bail!(
                "database update failed: {error:#}; automatic rollback failed: {rollback_error:#}. Retained transaction at {}; run gsearch delete --hnsw <database> --recover",
                root.display()
            );
        }
        fs::remove_dir_all(&root)
            .with_context(|| format!("cleaning failed transaction {}", root.display()))?;
        return Err(error);
    }
    // Once all new files are installed, moving the marker makes the new
    // database available. Backups can then be removed without risking it.
    let completed = database.join(format!(
        ".gsearch-update-complete-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::rename(&root, &completed).with_context(|| format!(
        "finalizing update transaction; after ensuring no other GSearch process is using the database, recover with: gsearch delete --hnsw {} --recover",
        database.display()
    ))?;
    if let Err(error) = fs::remove_dir_all(&completed) {
        eprintln!(
            "Warning: updated database is complete, but old transaction files remain at {}: {error}",
            completed.display()
        );
    }
    Ok(())
}

fn stage_optional_csv(
    database: &Path,
    stage: &Path,
    dictionary: &SeqDict,
    files: &mut Vec<&'static str>,
) -> Result<()> {
    if database.join("seqdict.csv").is_file() {
        let mut writer = csv::Writer::from_path(stage.join("seqdict.csv"))?;
        for item in &dictionary.0 {
            writer.write_record([item.get_id().get_path()])?;
        }
        writer.flush()?;
        files.push("seqdict.csv");
    }
    Ok(())
}

/// Safely replace an existing database after GSearch's `add` command. HNSW
/// reloads may refuse to overwrite a mapped source, so write to a new stage.
pub fn save_updated_index<T>(
    database: &Path,
    hnsw: &Hnsw<T, DistHamming>,
    dictionary: &SeqDict,
    params: &ProcessingParams,
    state: &ProcessingState,
) -> Result<()>
where
    T: Clone + Copy + Send + Sync + Serialize + DeserializeOwned + Debug + bytemuck::Pod,
    DistHamming: Distance<T>,
{
    validate_graph(hnsw, dictionary)?;
    transaction(database, |stage| {
        let saved = hnsw
            .file_dump(stage, "hnswdump")
            .context("saving updated HNSW index")?;
        ensure!(saved == "hnswdump", "unexpected HNSW dump name {saved}");
        write_dictionary(&stage.join("seqdict.json"), dictionary)?;
        write_json(&stage.join("parameters.json"), params)?;
        write_json(&stage.join("processing_state.json"), state)?;
        let mut files = REQUIRED_FILES.to_vec();
        files.extend(["parameters.json", "processing_state.json"]);
        stage_optional_csv(database, stage, dictionary, &mut files)?;
        Ok(files)
    })
}

/// Delete genomes in place. Every name must be an exact stored path or an
/// unambiguous filename. Repeated names are ignored.
pub fn delete_genomes(
    database: &Path,
    list: &Path,
    beam: Option<usize>,
    degree: usize,
    threads: usize,
) -> Result<()> {
    ensure!(
        database.is_dir(),
        "database directory does not exist: {}",
        database.display()
    );
    ensure_no_pending_delete(database)?;
    let names = read_names(list)?;
    let mut dictionary =
        SeqDict::reload_json(&database.join("seqdict.json")).map_err(anyhow::Error::msg)?;
    let ids = resolve_names(&dictionary, &names)?;
    ensure!(!ids.is_empty(), "no genomes matched the deletion list");
    let type_name = get_hnsw_type(database)?;
    transaction(database, |stage| {
        match type_name.as_str() {
            "u8" => stage_delete::<u8>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "u16" => stage_delete::<u16>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "u32" => stage_delete::<u32>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "u64" => stage_delete::<u64>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "i32" => stage_delete::<i32>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "f32" => stage_delete::<f32>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            "f64" => stage_delete::<f64>(
                database,
                stage,
                &mut dictionary,
                &ids,
                beam,
                degree,
                threads,
            )?,
            other => bail!("unsupported HNSW sketch element type: {other}"),
        }
        let mut files = REQUIRED_FILES.to_vec();
        if stage.join("seqdict.csv").exists() {
            files.push("seqdict.csv");
        }
        Ok(files)
    })?;
    println!(
        "Updated database: {} ({} live genomes; {} reserved ID slots)",
        database.display(),
        dictionary.get_nb_live_entries(),
        dictionary.get_nb_entries()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::idsketch::{Id, ItemDict};

    fn item(path: &str) -> ItemDict {
        ItemDict::new(Id::new(&path.to_owned(), "seq"), 12)
    }

    #[test]
    fn names_are_exact_deduplicated_and_ambiguous_basenames_fail() {
        let dict = SeqDict(vec![
            item("a/one.fna.gz"),
            item("b/two.fna.gz"),
            item("c/one.fna.gz"),
        ]);
        assert_eq!(
            resolve_names(&dict, &["two.fna.gz".into(), "two.fna.gz".into()]).unwrap(),
            [1]
        );
        assert_eq!(resolve_names(&dict, &["a/one.fna.gz".into()]).unwrap(), [0]);
        assert!(resolve_names(&dict, &["one.fna.gz".into()]).is_err());
        assert!(resolve_names(&dict, &["missing.fna.gz".into()]).is_err());
        assert!(resolve_names(&dict, &["wrong/two.fna.gz".into()]).is_err());
    }

    #[test]
    fn deleted_slots_are_stable_and_backward_compatible() {
        let mut item: ItemDict =
            serde_json::from_str(r#"{"id":{"path":"x.fna.gz","fasta_id":"a"},"len":42}"#).unwrap();
        assert!(!item.is_deleted());
        item.mark_deleted();
        let restored: ItemDict =
            serde_json::from_str(&serde_json::to_string(&item).unwrap()).unwrap();
        assert!(restored.is_deleted());
        assert_eq!(restored.get_len(), 0);
        assert!(restored.get_id().get_path().is_empty());
    }
}

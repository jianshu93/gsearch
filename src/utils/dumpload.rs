//! a small module dedicated to dump reload parameters, seqdict ...
//! common to dna and aa processing
//!

use serde::{de::DeserializeOwned, Serialize};
use std::path::{Path, PathBuf};

use std::fmt::Debug;

use hnsw_rs::prelude::*;

use crate::utils::{files::ProcessingState, idsketch::*, parameters::*};

// This function dumps hnsw , seqdict and processing params in the same directory given by dump_path_ref
pub fn dumpall<Sig>(
    dump_path_ref: &PathBuf,
    hnsw: &Hnsw<Sig, DistHamming>,
    seqdict: &SeqDict,
    processing_params: &ProcessingParams,
    state: &ProcessingState,
) -> anyhow::Result<(), String>
where
    Sig: Clone + Copy + Send + Sync + Serialize + DeserializeOwned + Debug + bytemuck::Pod,
    DistHamming: Distance<Sig>,
{
    if hnsw.get_nb_point() == 0 {
        return Err("cannot dump an empty HNSW index".to_owned());
    }
    // A reloaded HNSW may write a new suffixed filename to avoid modifying a
    // mapped source. Stage updates in a fresh directory and install the exact
    // filenames that request and add subsequently read.
    if dump_path_ref.join("hnswdump.hnsw.graph").is_file() {
        return super::delete::save_updated_index(
            dump_path_ref, hnsw, seqdict, processing_params, state,
        )
        .map_err(|error| format!("{error:#}"));
    }
    for name in ["hnswdump.hnsw.data", "seqdict.json", "parameters.json", "processing_state.json"] {
        if dump_path_ref.join(name).exists() {
            return Err(format!("refusing to overwrite an incomplete database: {name} exists but the HNSW graph is missing"));
        }
    }
    let name = hnsw.file_dump(dump_path_ref, "hnswdump").map_err(|e| e.to_string())?;
    if name != "hnswdump" {
        return Err(format!("unexpected HNSW dump name: {name}"));
    }
    seqdict.dump(dump_path_ref.join("seqdict.json").to_string_lossy().into_owned())?;
    processing_params.dump_json(dump_path_ref)?;
    state.dump_json(dump_path_ref)?;
    Ok(())
} // end of dumpall

pub fn reload_seqdict(dump_path_ref: &PathBuf) -> SeqDict {
    // must reload seqdict
    let mut filepath = dump_path_ref.clone();
    filepath.push("seqdict.json");
    let res_reload = SeqDict::reload_json(&filepath);
    if res_reload.is_err() {
        let cwd = std::env::current_dir();
        if cwd.is_ok() {
            log::info!("current directory : {:?}", cwd.unwrap());
        }
        log::error!("cannot reload SeqDict (file 'seq.json' from current directory");
        std::process::exit(1);
    } else {
        
        res_reload.unwrap()
    }
} // end of reload_seqdict

/// reload json dumped SeqDict and re-dump a summary a csv file containing filename.
// useful for clustering (coreset)
pub fn seqdict_jsontocsv(json_path_ref: &PathBuf) -> usize {
    println!("in seqdict_jsontocsv");
    let seqdict = reload_seqdict(json_path_ref);
    //
    let mut seqdict_csv_path = json_path_ref.clone();
    seqdict_csv_path.push(Path::new("seqdict.csv"));
    log::info!(
        "seqdict_jsontocsv rdump of seqdict in csv file : {:?}",
        seqdict_csv_path
    );
    //
    let rec_count = seqdict.dump_csv(&seqdict_csv_path);
    log::info!("seqdict_jsontocsv dumped nb record : {}", rec_count);
    //
    rec_count
}

// retrieve or allocate a SeqDict depending on use case
pub fn get_seqdict(
    dump_path_ref: &PathBuf,
    other_params: &ComputingParams,
) -> anyhow::Result<SeqDict> {
    //
    let seqdict = if other_params.get_adding_mode() {
        reload_seqdict(dump_path_ref)
    } else {
        SeqDict::new(100000)
    };
    //
    Ok(seqdict)
} // end of get_seqdict

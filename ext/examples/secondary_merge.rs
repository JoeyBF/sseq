//! Merges the stores of `SECONDARY_JOB` shards into one store for the final secondary run.

use std::{path::PathBuf, sync::Arc};

use algebra::module::Module;
use ext::{
    chain_complex::ChainComplex,
    save::{SaveDirectory, SaveKind},
};
use maybe_rayon::prelude::*;
use sseq::coordinates::{Bidegree, BidegreeGenerator};

/// Usage: `secondary_merge <final_store> <max_n> <max_s> <shard_store>...`.
///
/// Each shard store holds what `SECONDARY_JOB = s` wrote: the composites of row s and the
/// intermediates of row s + 1. Shards must not share a store while they run, because a store keeps
/// several rows of s in one file and concurrent processes would overwrite each other's rows; this
/// copies every composite and intermediate of every shard into `final_store`, generator by
/// generator, through the store's own atomic writes. Generators already in `final_store` are kept.
/// Prints how many values each shard contributed.
fn main() -> anyhow::Result<()> {
    ext::utils::init_logging()?;
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() >= 5,
        "usage: secondary_merge <final_store> <max_n> <max_s> <shard_store>..."
    );
    let max = Bidegree::n_s(args[2].parse()?, args[3].parse()?);
    let res = Arc::new(ext::utils::construct("S_2@milnor", Some(PathBuf::from(&args[1])))?);
    res.compute_through_stem(max);
    let target = res.save_dir().store().expect("the final store").clone();

    for shard in &args[4..] {
        let dir = SaveDirectory::try_from(Some(PathBuf::from(shard)))?;
        let source = dir.store().expect("a shard store");
        let mut copied = 0usize;
        for kind in [SaveKind::SecondaryComposite, SaveKind::SecondaryIntermediate] {
            for s in 2..=max.s() {
                let module = res.module(s);
                let gens: Vec<BidegreeGenerator> = (0..=max.n() + s)
                    .filter(|&t| res.has_computed_bidegree(Bidegree::s_t(s, t)))
                    .flat_map(|t| {
                        (0..module.number_of_gens_in_degree(t))
                            .map(move |i| BidegreeGenerator::s_t(s, t, i))
                    })
                    .collect();
                copied += gens
                    .into_maybe_par_iter()
                    .map(|g| -> anyhow::Result<usize> {
                        if target.read(kind, g)?.is_some() {
                            return Ok(0);
                        }
                        match source.read(kind, g)? {
                            Some(data) => {
                                target.write(kind, g, &data)?;
                                Ok(1)
                            }
                            None => Ok(0),
                        }
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .into_iter()
                    .sum::<usize>();
            }
        }
        eprintln!("MERGE {shard}: {copied} values");
    }
    Ok(())
}

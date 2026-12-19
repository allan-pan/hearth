//! Read-only directory-backed catalog over a Hearth `TableStore` root directory.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::RwLock;

use engine::catalog::Catalog;
use storage::store::load_readonly;
use storage::table::Snapshot;

use crate::error::{CliError, CliResult};

pub(crate) struct DirCatalog {
    root_dir: PathBuf,
    tables: RwLock<BTreeMap<String, Snapshot>>,
}

impl DirCatalog {
    pub(crate) fn open(root_dir: PathBuf) -> CliResult<Self> {
        let tables = load_readonly(&root_dir).map_err(|e| {
            CliError::Recoverable(format!(
                "cannot open data directory '{}': {e}",
                root_dir.display()
            ))
        })?;
        Ok(Self {
            root_dir,
            tables: RwLock::new(tables),
        })
    }

    pub(crate) fn reload(&self) -> CliResult<usize> {
        let loaded = load_readonly(&self.root_dir)?;
        let count = loaded.len();
        *self.tables.write().unwrap() = loaded;
        Ok(count)
    }

    pub(crate) fn tables(&self) -> Vec<(String, Snapshot)> {
        self.tables
            .read()
            .unwrap()
            .iter()
            .map(|(name, snap)| (name.clone(), snap.clone()))
            .collect()
    }
}

impl Catalog for DirCatalog {
    fn table(&self, name: &str) -> Option<Snapshot> {
        self.tables.read().unwrap().get(name).cloned()
    }
}

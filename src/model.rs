use serde::Deserialize;

pub const MANUAL_IMPORT_THRESHOLD_BYTES: u64 = 100_000_000;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Catalog {
    pub schema_version: u32,
    pub assets: Vec<ModelAsset>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelAsset {
    pub id: String,
    pub version: String,
    pub stage: String,
    pub file_name: String,
    pub source_url: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub license: String,
    pub license_url: String,
    pub backend_variants: Vec<String>,
    pub archive_members: Vec<String>,
    pub enabled: bool,
    #[serde(default)]
    pub manual_only: bool,
}

impl ModelAsset {
    pub fn requires_manual_import(&self) -> bool {
        self.manual_only || self.size_bytes > MANUAL_IMPORT_THRESHOLD_BYTES
    }

    pub fn is_installable(&self) -> bool {
        self.enabled
            && self.size_bytes > 0
            && self.sha256.as_deref().is_some_and(|hash| {
                hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
    }
}

pub fn catalog() -> Result<Catalog, serde_json::Error> {
    serde_json::from_str(include_str!("../models/catalog.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn threshold_is_strictly_above_100_mb() {
        let catalog = catalog().expect("catalog parses");
        let mut asset = catalog.assets.into_iter().next().expect("asset");

        asset.size_bytes = MANUAL_IMPORT_THRESHOLD_BYTES - 1;
        assert!(!asset.requires_manual_import());
        asset.size_bytes = MANUAL_IMPORT_THRESHOLD_BYTES;
        assert!(!asset.requires_manual_import());
        asset.size_bytes = MANUAL_IMPORT_THRESHOLD_BYTES + 1;
        assert!(asset.requires_manual_import());
    }

    #[test]
    fn catalog_ids_are_unique_and_urls_are_https() {
        let catalog = catalog().expect("catalog parses");
        let mut ids = HashSet::new();

        assert_eq!(catalog.schema_version, 1);
        assert!(!catalog.assets.is_empty());
        for asset in catalog.assets {
            assert!(ids.insert(asset.id));
            assert!(asset.source_url.starts_with("https://"));
            assert!(asset.license_url.starts_with("https://"));
            assert!(!asset.file_name.is_empty());
        }
    }

    #[test]
    fn distribution_requires_opt_in_size_and_pinned_hash() {
        let catalog = catalog().expect("catalog parses");
        let mut asset = catalog.assets.into_iter().next().expect("asset");

        asset.enabled = false;
        assert!(!asset.is_installable());
        asset.enabled = true;
        asset.sha256 = Some("a".repeat(64));
        assert!(asset.is_installable());
        asset.sha256 = Some("not-a-hash".to_string());
        assert!(!asset.is_installable());
        asset.sha256 = Some("A".repeat(64));
        assert!(asset.is_installable());
        asset.size_bytes = 0;
        assert!(!asset.is_installable());
    }

    #[test]
    fn selected_models_follow_manual_import_rule() {
        let catalog = catalog().expect("catalog parses");

        for id in [
            "whisper-small-qnn-w8a16",
            "whisper-large-v3-turbo-qnn-w8a16",
            "whisper-small-generic",
            "mms-fa-multilingual-uroman",
        ] {
            let asset = catalog
                .assets
                .iter()
                .find(|asset| asset.id == id)
                .expect("selected model");
            assert!(asset.requires_manual_import());
        }

        for id in [
            "silero-vad-w8a16-float-io",
            "silero-vad-w8a16-float-io-unroll16",
        ] {
            assert!(catalog
                .assets
                .iter()
                .find(|asset| asset.id == id)
                .expect("converted NPU model")
                .requires_manual_import());
        }

        for id in ["silero-vad-float", "kim-vocal-2", "english-mfa-v3-1-0"] {
            let asset = catalog
                .assets
                .iter()
                .find(|asset| asset.id == id)
                .expect("small model");
            assert!(!asset.requires_manual_import());
        }
    }
}

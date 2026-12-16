//! Ed25519 detached and embedded signature bundles for MCF containers.
//!
//! Signing a detached `.mcf.sig.json` bundle binds the publisher's Ed25519 key
//! to both the container's `integrity.v1` BLAKE3 `root_digest` and the
//! whole-file SHA-256 (matching Hugging Face Git-LFS / Xet OIDs and OCI
//! digests) without mutating the `.mcf` file itself.

use std::fs;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::aux_data::{AuxData, AuxKind};
use crate::error::{McfError, Result};
use crate::integrity::{
    Provenance, SIGNATURE_ENTRY_NAME, VerifyMode, file_sha256, hex_decode, hex_encode,
    verify_container,
};
use crate::reader::File;
use crate::section::SectionType;

/// Signature bundle schema version.
pub const SIGNATURE_BUNDLE_VERSION: u32 = 1;
const SIG_DOMAIN: &[u8] = b"mantle-mcf-sig-v1\0";

/// Serialized Ed25519 key file (public or secret).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyFile {
    pub version: u32,
    pub algorithm: String,
    pub key_id: String,
    pub key_hex: String,
}

/// Subject committed to by a [`SignatureBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureSubject {
    pub root_digest: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_size: Option<u64>,
}

/// Detached (`.mcf.sig.json`) or embedded (`signature.v1`) signature bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureBundle {
    pub version: u32,
    pub algorithm: String,
    pub key_id: String,
    pub public_key: String,
    pub subject: SignatureSubject,
    pub signature: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
}

/// Newly generated Ed25519 keypair in portable [`KeyFile`] form.
#[derive(Clone, Debug)]
pub struct GeneratedKeypair {
    pub secret: KeyFile,
    pub public: KeyFile,
}

/// Generates a fresh Ed25519 keypair using the OS CSPRNG.
pub fn generate_keypair() -> Result<GeneratedKeypair> {
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed)
        .map_err(|err| McfError::Signature(format!("OS randomness failed: {err}")))?;
    let signing = SigningKey::from_bytes(&seed);
    let verifying = signing.verifying_key();
    let key_id = compute_key_id(verifying.as_bytes());
    Ok(GeneratedKeypair {
        secret: KeyFile {
            version: 1,
            algorithm: "ed25519-secret".to_string(),
            key_id: key_id.clone(),
            key_hex: hex_encode(&seed),
        },
        public: KeyFile {
            version: 1,
            algorithm: "ed25519-public".to_string(),
            key_id,
            key_hex: hex_encode(verifying.as_bytes()),
        },
    })
}

/// Writes a secret key file with restrictive `0600` permissions on Unix.
pub fn write_secret_key_file(path: impl AsRef<Path>, key: &KeyFile) -> Result<()> {
    let json = serde_json::to_string_pretty(key)
        .map_err(|err| McfError::Signature(format!("encode secret key: {err}")))?;
    let path = path.as_ref();
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(json.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        fs::write(path, format!("{json}\n"))?;
    }
    Ok(())
}

/// Writes a public key file.
pub fn write_public_key_file(path: impl AsRef<Path>, key: &KeyFile) -> Result<()> {
    let json = serde_json::to_string_pretty(key)
        .map_err(|err| McfError::Signature(format!("encode public key: {err}")))?;
    fs::write(path, format!("{json}\n"))?;
    Ok(())
}

/// Loads a public key from either a JSON [`KeyFile`] or raw 64-char hex string.
pub fn parse_public_key(raw: &str) -> Result<([u8; 32], String)> {
    let trimmed = raw.trim();
    let hex = if trimmed.starts_with('{') {
        let kf: KeyFile = serde_json::from_str(trimmed)
            .map_err(|err| McfError::Signature(format!("parse public key JSON: {err}")))?;
        if kf.algorithm != "ed25519-public" {
            return Err(McfError::Signature(format!(
                "expected ed25519-public key, got {:?}",
                kf.algorithm
            )));
        }
        kf.key_hex
    } else {
        trimmed.to_string()
    };
    let bytes = hex_decode(&hex)
        .ok_or_else(|| McfError::Signature("public key is not valid hex".to_string()))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| McfError::Signature("public key must be 32 bytes".to_string()))?;
    // Validate point decoding.
    let _ = VerifyingKey::from_bytes(&arr)
        .map_err(|err| McfError::Signature(format!("invalid ed25519 public key: {err}")))?;
    let key_id = compute_key_id(&arr);
    Ok((arr, key_id))
}

/// Loads a secret key from a JSON [`KeyFile`] or raw 64-char hex seed.
pub fn parse_secret_key(raw: &str) -> Result<SigningKey> {
    let trimmed = raw.trim();
    let hex = if trimmed.starts_with('{') {
        let kf: KeyFile = serde_json::from_str(trimmed)
            .map_err(|err| McfError::Signature(format!("parse secret key JSON: {err}")))?;
        if kf.algorithm != "ed25519-secret" {
            return Err(McfError::Signature(format!(
                "expected ed25519-secret key, got {:?}",
                kf.algorithm
            )));
        }
        kf.key_hex
    } else {
        trimmed.to_string()
    };
    let bytes = hex_decode(&hex)
        .ok_or_else(|| McfError::Signature("secret key is not valid hex".to_string()))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| McfError::Signature("secret key seed must be 32 bytes".to_string()))?;
    Ok(SigningKey::from_bytes(&arr))
}

/// Signs an MCF container on disk, verifying its `integrity.v1` manifest first
/// and committing to both `root_digest` and the whole-file SHA-256.
pub fn sign_container_file(
    mcf_path: impl AsRef<Path>,
    secret_key: &SigningKey,
    provenance: Option<Provenance>,
) -> Result<SignatureBundle> {
    let path = mcf_path.as_ref();
    let container = File::open(path)?;
    let report = verify_container(&container, VerifyMode::Full)?;
    let root_digest = report.root_digest.ok_or_else(|| {
        McfError::Signature(
            "container has no integrity.v1 section; pack/quantize with integrity enabled first"
                .to_string(),
        )
    })?;
    let (sha256, file_size) = file_sha256(path)?;
    let subject = SignatureSubject {
        root_digest,
        file_sha256: Some(sha256),
        file_size: Some(file_size),
    };
    let provenance = provenance.or(report.provenance);
    Ok(sign_subject(secret_key, subject, provenance))
}

/// Signs a [`SignatureSubject`] directly (also usable for embedded `signature.v1`).
pub fn sign_subject(
    secret_key: &SigningKey,
    subject: SignatureSubject,
    provenance: Option<Provenance>,
) -> SignatureBundle {
    let verifying = secret_key.verifying_key();
    let payload = canonical_signing_bytes(&subject);
    let sig: Signature = secret_key.sign(&payload);
    SignatureBundle {
        version: SIGNATURE_BUNDLE_VERSION,
        algorithm: "ed25519".to_string(),
        key_id: compute_key_id(verifying.as_bytes()),
        public_key: hex_encode(verifying.as_bytes()),
        subject,
        signature: hex_encode(&sig.to_bytes()),
        provenance,
    }
}

/// Reads an optional embedded `signature.v1` bundle from section `0x0108 AuxData`.
pub fn read_embedded_signature(file: &File) -> Result<Option<SignatureBundle>> {
    let Some(raw) = file.read_metadata_section(SectionType::AUX_DATA)? else {
        return Ok(None);
    };
    let aux = AuxData::parse(&raw)?;
    let Some(entry) = aux.get(SIGNATURE_ENTRY_NAME) else {
        return Ok(None);
    };
    if entry.kind != AuxKind::Json {
        return Err(McfError::Signature(
            "signature.v1 entry must have JSON kind".to_string(),
        ));
    }
    let bundle: SignatureBundle = serde_json::from_slice(entry.payload)
        .map_err(|err| McfError::Signature(format!("parse signature.v1: {err}")))?;
    Ok(Some(bundle))
}

/// Verifies `bundle` against `expected_public_key`, the verified container
/// `root_digest`, and (if present in the bundle and `mcf_path` is provided)
/// the whole-file SHA-256 and file size.
pub fn verify_signature_bundle(
    bundle: &SignatureBundle,
    expected_public_key: &[u8; 32],
    container_root_digest: &str,
    mcf_path: Option<&Path>,
) -> Result<()> {
    if bundle.version != SIGNATURE_BUNDLE_VERSION {
        return Err(McfError::Signature(format!(
            "unsupported signature bundle version {}",
            bundle.version
        )));
    }
    if bundle.algorithm != "ed25519" {
        return Err(McfError::Signature(format!(
            "unsupported signature algorithm {:?}",
            bundle.algorithm
        )));
    }
    let bundle_pk_bytes = hex_decode(&bundle.public_key)
        .ok_or_else(|| McfError::Signature("bundle public_key is not valid hex".to_string()))?;
    if bundle_pk_bytes.as_slice() != expected_public_key.as_slice() {
        return Err(McfError::Signature(
            "signature public key does not match trusted key".to_string(),
        ));
    }
    let verifying = VerifyingKey::from_bytes(expected_public_key)
        .map_err(|err| McfError::Signature(format!("invalid public key: {err}")))?;
    let sig_bytes = hex_decode(&bundle.signature)
        .ok_or_else(|| McfError::Signature("signature is not valid hex".to_string()))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| McfError::Signature("ed25519 signature must be 64 bytes".to_string()))?;
    let signature = Signature::from_bytes(&sig_arr);
    let payload = canonical_signing_bytes(&bundle.subject);
    verifying
        .verify(&payload, &signature)
        .map_err(|_| McfError::Signature("cryptographic signature is invalid".to_string()))?;

    if bundle.subject.root_digest != container_root_digest {
        return Err(McfError::Signature(
            "signed root_digest does not match container integrity.v1".to_string(),
        ));
    }
    if let (Some(want_sha), Some(path)) = (bundle.subject.file_sha256.as_deref(), mcf_path) {
        let (got_sha, got_size) = file_sha256(path)?;
        if got_sha != want_sha {
            return Err(McfError::Signature(
                "signed file SHA-256 does not match container file".to_string(),
            ));
        }
        if let Some(want_size) = bundle.subject.file_size
            && got_size != want_size
        {
            return Err(McfError::Signature(
                "signed file size does not match container file".to_string(),
            ));
        }
    } else if let (Some(want_size), Some(path)) = (bundle.subject.file_size, mcf_path) {
        let got_size = fs::metadata(path)?.len();
        if got_size != want_size {
            return Err(McfError::Signature(
                "signed file size does not match container file".to_string(),
            ));
        }
    }
    Ok(())
}

fn canonical_signing_bytes(subject: &SignatureSubject) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(SIG_DOMAIN);
    out.extend_from_slice(subject.root_digest.as_bytes());
    out.push(0);
    if let Some(sha) = &subject.file_sha256 {
        out.extend_from_slice(sha.as_bytes());
    }
    out.push(0);
    if let Some(size) = subject.file_size {
        out.extend_from_slice(&size.to_le_bytes());
    }
    out
}

fn compute_key_id(public_key: &[u8; 32]) -> String {
    let hash = blake3::hash(public_key);
    hash.to_hex()[..16].to_string()
}

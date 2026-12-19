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
    verify_container_set,
};
use crate::reader::File;
use crate::section::SectionType;
use crate::split::ContainerSet;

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

// RFC 8410 SubjectPublicKeyInfo prefix for Ed25519 (OID 1.3.101.112).
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];
// RFC 8410 PKCS#8 v1 PrivateKeyInfo prefix for Ed25519 (OID 1.3.101.112).
const ED25519_PKCS8_V1_PREFIX: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];
// RFC 8410 OneAsymmetricKey (v2) inner prefix after the outer SEQUENCE tag + length.
const ED25519_PKCS8_V2_INNER: [u8; 14] = [
    0x02, 0x01, 0x01, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

/// Loads an Ed25519 public key from a PEM (`PUBLIC KEY`), JSON [`KeyFile`], or
/// raw 64-char hex string.
pub fn parse_public_key(raw: &str) -> Result<([u8; 32], String)> {
    let trimmed = raw.trim();
    let arr: [u8; 32] = if trimmed.starts_with("-----BEGIN ") {
        let der = decode_pem(trimmed, "PUBLIC KEY")?;
        if der.len() != ED25519_SPKI_PREFIX.len() + 32 || !der.starts_with(&ED25519_SPKI_PREFIX) {
            return Err(McfError::Signature(
                "PEM public key is not an RFC 8410 Ed25519 SubjectPublicKeyInfo".to_string(),
            ));
        }
        der[ED25519_SPKI_PREFIX.len()..]
            .try_into()
            .expect("32-byte key")
    } else {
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
        bytes
            .try_into()
            .map_err(|_| McfError::Signature("public key must be 32 bytes".to_string()))?
    };
    // Validate point decoding.
    let _ = VerifyingKey::from_bytes(&arr)
        .map_err(|err| McfError::Signature(format!("invalid ed25519 public key: {err}")))?;
    let key_id = compute_key_id(&arr);
    Ok((arr, key_id))
}

/// Loads an Ed25519 private key from an OpenSSL PKCS#8 PEM (`PRIVATE KEY`),
/// JSON [`KeyFile`], or raw 64-char hex seed.
pub fn parse_secret_key(raw: &str) -> Result<SigningKey> {
    let trimmed = raw.trim();
    let arr: [u8; 32] = if trimmed.starts_with("-----BEGIN ") {
        let der = decode_pem(trimmed, "PRIVATE KEY")?;
        let is_v1 = der.len() == ED25519_PKCS8_V1_PREFIX.len() + 32
            && der.starts_with(&ED25519_PKCS8_V1_PREFIX);
        let is_v2 = der.len() >= 48 && der[0] == 0x30 && der[2..16] == ED25519_PKCS8_V2_INNER;
        if !is_v1 && !is_v2 {
            return Err(McfError::Signature(
                "PEM private key is not an unencrypted RFC 8410 Ed25519 PKCS#8 key".to_string(),
            ));
        }
        der[16..48].try_into().expect("32-byte seed")
    } else {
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
        bytes
            .try_into()
            .map_err(|_| McfError::Signature("secret key seed must be 32 bytes".to_string()))?
    };
    Ok(SigningKey::from_bytes(&arr))
}

fn decode_pem(raw: &str, label: &str) -> Result<Vec<u8>> {
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let mut in_block = false;
    let mut b64 = String::new();
    for line in raw.lines().map(str::trim) {
        if !in_block {
            if line == begin {
                in_block = true;
            }
            continue;
        }
        if line == end {
            return decode_base64(&b64);
        }
        b64.push_str(line);
    }
    Err(McfError::Signature(format!(
        "missing PEM block {begin:?} .. {end:?}"
    )))
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(McfError::Signature(
            "invalid base64 length in PEM".to_string(),
        ));
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (idx + 1) * 4 == bytes.len();
        let a = val(chunk[0]).ok_or_else(|| McfError::Signature("invalid base64".to_string()))?;
        let b = val(chunk[1]).ok_or_else(|| McfError::Signature("invalid base64".to_string()))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(McfError::Signature("invalid base64 padding".to_string()));
            }
            break;
        }
        let c = val(chunk[2]).ok_or_else(|| McfError::Signature("invalid base64".to_string()))?;
        out.push((b << 4) | (c >> 2));
        if chunk[3] == b'=' {
            if !is_last {
                return Err(McfError::Signature("invalid base64 padding".to_string()));
            }
            break;
        }
        let d = val(chunk[3]).ok_or_else(|| McfError::Signature("invalid base64".to_string()))?;
        out.push((c << 6) | d);
    }
    Ok(out)
}

/// Signs an MCF container on disk, verifying its `integrity.v1` manifest first
/// and committing to both `root_digest` and the whole-file SHA-256.
pub fn sign_container_file(
    mcf_path: impl AsRef<Path>,
    secret_key: &SigningKey,
    provenance: Option<Provenance>,
) -> Result<SignatureBundle> {
    let path = mcf_path.as_ref();
    let set = ContainerSet::open(path)?;
    let report = verify_container_set(&set, VerifyMode::Full)?;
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

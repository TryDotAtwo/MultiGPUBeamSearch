//! Permutation layout shared by ABI inspection and resident rank admission.
use crate::{Error, Result};
use beam_core::{CandidateMeta, Domain, Hash128};
use serde::{Deserialize, Serialize};
use std::mem::{align_of, size_of};

pub(crate) const EXPECTED_GEOMETRY_ENV: &str = "BEAM_EXPECTED_NATIVE_GEOMETRY";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Geometry {
    pub state_len: u32,
    pub move_count: u32,
    pub state_alignment: Option<u32>,
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PermutationLayout {
    pub abi_version: u32,
    pub state_len: u32,
    pub storage_len: u32,
    pub state_alignment: u32,
    pub move_count: u32,
    pub candidate_bytes: u32,
    pub candidate_alignment: u32,
    pub hash_bytes: u32,
    pub hash_alignment: u32,
}

impl From<beam_native_sys::Layout> for PermutationLayout {
    fn from(layout: beam_native_sys::Layout) -> Self {
        Self {
            abi_version: beam_native_sys::ABI_VERSION,
            state_len: layout.state_len,
            storage_len: layout.storage_len,
            state_alignment: layout.state_alignment,
            move_count: layout.move_count,
            candidate_bytes: layout.candidate_bytes,
            candidate_alignment: layout.candidate_alignment,
            hash_bytes: layout.hash_bytes,
            hash_alignment: layout.hash_alignment,
        }
    }
}

impl PermutationLayout {
    /// Validate a standalone library using its own specialization.
    pub fn domain(&self) -> Result<Domain> {
        self.checked_domain(self.state_len, self.move_count, self.state_alignment)
    }

    pub fn checked_domain(
        &self,
        state_len: u32,
        move_count: u32,
        state_alignment: u32,
    ) -> Result<Domain> {
        let domain = Domain::permutation(u64::from(state_len), move_count, state_alignment)?;
        let storage_len = u32::try_from(domain.state_bytes()?)
            .map_err(|_| beam_core::ContractError::Overflow("native permutation storage"))?;
        let expected = Self {
            abi_version: beam_native_sys::ABI_VERSION,
            state_len,
            storage_len,
            state_alignment,
            move_count,
            candidate_bytes: size_of::<CandidateMeta>() as u32,
            candidate_alignment: align_of::<CandidateMeta>() as u32,
            hash_bytes: size_of::<Hash128>() as u32,
            hash_alignment: align_of::<Hash128>() as u32,
        };
        if *self != expected {
            return Err(Error::Message(format!(
                "native ABI layout mismatch: required={expected:?} available={self:?}"
            )));
        }
        Ok(domain)
    }

    pub fn check_build(
        &self,
        state_len: u32,
        storage_len: u32,
        move_count: u32,
        state_alignment: u32,
    ) -> Result<()> {
        self.checked_domain(state_len, move_count, state_alignment)?;
        if self.storage_len != storage_len {
            return Err(Error::Message(format!(
                "native ABI storage differs from the build: required={storage_len} available={}",
                self.storage_len
            )));
        }
        Ok(())
    }
}

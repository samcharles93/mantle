//! Text-to-token encoding shared by the subcommands that prompt a model.

use mantle_tokenizer::Tokenizer;

/// Encodes `text` into the i32 vocabulary ids the runners take.
pub(crate) fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
    Ok(tokenizer
        .encode(text)
        .map_err(|e| e.to_string())?
        .iter()
        .map(|&id| id as i32)
        .collect())
}

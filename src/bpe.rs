//! Hugging Face `tokenizer.json` byte-level BPE (LFM2, Qwen3). Encode/decode only; the input
//! is not NFC-normalized.
use fancy_regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub struct Bpe {
    ids: HashMap<Vec<u8>, u32>,
    bytes: HashMap<u32, Vec<u8>>,
    merges: HashMap<(Vec<u8>, Vec<u8>), u32>,
    /// Added tokens, longest first.
    added: Vec<(String, u32)>,
    split: Regex,
}

/// GPT-2 byte <-> printable char table, inverted.
fn char_to_byte() -> HashMap<char, u8> {
    let mut m = HashMap::new();
    let mut extra = 0u32;
    for b in 0u32..256 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable { b } else { extra += 1; 255 + extra };
        m.insert(char::from_u32(c).unwrap(), b as u8);
    }
    m
}

/// The split pattern comes from the model's own pre-tokenizer (digit grouping differs).
fn split_regex(pre: &Value) -> io::Result<Regex> {
    let parts = pre["pretokenizers"].as_array().cloned().unwrap_or_else(|| vec![pre.clone()]);
    let pat = parts.iter().find_map(|p| p["pattern"]["Regex"].as_str()).ok_or_else(|| bad("no split regex"))?;
    Regex::new(pat).map_err(bad)
}

fn bad(e: impl ToString) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, e.to_string()) }

impl Bpe {
    pub fn load(dir: &Path) -> io::Result<Self> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer.json"))?).map_err(bad)?;
        let table = char_to_byte();
        let raw = |s: &str| -> Vec<u8> { s.chars().filter_map(|c| table.get(&c).copied()).collect() };
        let mut ids = HashMap::new();
        let mut bytes = HashMap::new();
        for (tok, id) in v["model"]["vocab"].as_object().ok_or_else(|| bad("no vocab"))? {
            let id = id.as_u64().ok_or_else(|| bad("vocab id"))? as u32;
            ids.insert(raw(tok), id);
            bytes.insert(id, raw(tok));
        }
        let mut merges = HashMap::new();
        for (rank, m) in v["model"]["merges"].as_array().ok_or_else(|| bad("no merges"))?.iter().enumerate() {
            // Either "a b" or ["a","b"].
            let (a, b) = match m {
                Value::String(s) => s.split_once(' ').ok_or_else(|| bad("merge"))?,
                _ => (m[0].as_str().ok_or_else(|| bad("merge"))?, m[1].as_str().ok_or_else(|| bad("merge"))?),
            };
            merges.insert((raw(a), raw(b)), rank as u32);
        }
        let mut added = vec![];
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            let (Some(s), Some(id)) = (t["content"].as_str(), t["id"].as_u64()) else { continue };
            added.push((s.to_string(), id as u32));
            bytes.insert(id as u32, s.as_bytes().to_vec());
        }
        added.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        Ok(Self { ids, bytes, merges, added, split: split_regex(&v["pre_tokenizer"])? })
    }


    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            let next = self.added.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id)))
                .min_by_key(|&(p, len, _)| (p, std::cmp::Reverse(len)));
            let (head, tail) = match next {
                Some((p, len, _)) => (&rest[..p], &rest[p + len..]),
                None => (rest, ""),
            };
            for m in self.split.find_iter(head).flatten() {
                self.bpe(m.as_str().as_bytes(), &mut out);
            }
            if let Some((_, _, id)) = next { out.push(id as i32); }
            rest = tail;
        }
        out
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<i32>) {
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        loop {
            let best = parts.windows(2).enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0].clone(), w[1].clone())).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].extend(right);
        }
        out.extend(parts.iter().filter_map(|p| self.ids.get(p)).map(|&i| i as i32));
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let buf: Vec<u8> = ids.iter().filter_map(|&i| self.bytes.get(&(i as u32))).flatten().copied().collect();
        String::from_utf8_lossy(&buf).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_table_is_bijective() {
        let t = char_to_byte();
        assert_eq!(t.len(), 256);
        assert_eq!(t[&'Ġ'], b' ');
        assert_eq!(t[&'Ċ'], b'\n');
    }
}

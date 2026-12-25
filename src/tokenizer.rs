//! Qwen4 Tiktoken BPE tokenizer, ChatML formatter (with tools & reasoning effort),
//! and incremental `<think>` / `<tool_call>` output parser.

use base64::Engine as _;
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io;
use std::path::Path;

#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    pretokenize_regex: Option<String>,
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    #[serde(default)]
    special: bool,
}

pub struct Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_by_id: HashMap<u32, String>,
    special_list: Vec<(String, u32)>,
    pretokenize: Regex,
    pub im_end_id: u32,
    pub eos_ids: Vec<u32>,
    pub think_start_id: u32,
    pub think_end_id: u32,
}

impl Tokenizer {
    pub fn load(model_dir: &Path) -> io::Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("tokenizer_config.json"))?;
        let cfg: TokenizerConfig = serde_json::from_str(&cfg_text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let regex_str = cfg.pretokenize_regex.as_deref().unwrap_or(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        );
        let pretokenize = Regex::new(regex_str)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("regex: {e}")))?;

        let mut encoder = HashMap::with_capacity(256_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(256_000);

        let b64 = base64::engine::general_purpose::STANDARD;
        let tiktoken_text = std::fs::read_to_string(model_dir.join("tiktoken.model"))?;
        for line in tiktoken_text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((tok_b64, rank_s)) = line.split_once(' ') else {
                continue;
            };
            let bytes = b64
                .decode(tok_b64)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let rank: u32 = rank_s
                .parse()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let idx = rank as usize;
            if decoder.len() <= idx {
                decoder.resize(idx + 1, Vec::new());
            }
            decoder[idx] = bytes.clone();
            encoder.insert(bytes, rank);
        }

        let mut special_tokens = HashMap::new();
        let mut special_by_id = HashMap::new();
        for (id_s, tok) in cfg.added_tokens_decoder {
            if let Ok(id) = id_s.parse::<u32>() {
                special_tokens.insert(tok.content.clone(), id);
                special_by_id.insert(id, tok.content);
                let _ = tok.special;
            }
        }
        let mut special_list: Vec<(String, u32)> = special_tokens
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        // Match longest special token first.
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let im_end_id = *special_tokens.get("<|im_end|>").unwrap_or(&248046);
        let eot_id = *special_tokens.get("<|endoftext|>").unwrap_or(&248044);
        let think_start_id = *special_tokens.get("<think>").unwrap_or(&248068);
        let think_end_id = *special_tokens.get("</think>").unwrap_or(&248069);

        Ok(Self {
            encoder,
            decoder,
            special_by_id,
            special_list,
            pretokenize,
            im_end_id,
            eos_ids: vec![im_end_id, eot_id],
            think_start_id,
            think_end_id,
        })
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Encode text allowing special tokens (used for formatted ChatML prompts).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token occurrence.
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_list {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((ep, el, _)) => pos < ep || (pos == ep && tok.len() > el),
                    };
                    if replace {
                        earliest = Some((pos, tok.len(), *id));
                        if pos == 0 {
                            break;
                        }
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out);
                    }
                    out.push(id as i32);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) {
        let mut pos = 0;
        while pos < text.len() {
            match self.pretokenize.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.bpe_piece(text[pos..m.start()].as_bytes(), out);
                    }
                    self.bpe_piece(m.as_str().as_bytes(), out);
                    pos = m.end();
                }
                _ => {
                    self.bpe_piece(text[pos..].as_bytes(), out);
                    break;
                }
            }
        }
    }

    fn bpe_piece(&self, piece: &[u8], out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&id) = self.encoder.get(piece) {
            out.push(id as i32);
            return;
        }
        if piece.len() == 1 {
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id as i32);
            }
            return;
        }

        // Standard tiktoken byte-pair merge loop.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            parts.push((i, u32::MAX));
        }
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 >= parts.len() {
                return u32::MAX;
            }
            let span = &piece[parts[i].0..parts[i + 2].0];
            self.encoder.get(span).copied().unwrap_or(u32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = 0;
            for i in 0..parts.len().saturating_sub(2) {
                if parts[i].1 < min_rank {
                    min_rank = parts[i].1;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for i in 0..parts.len().saturating_sub(1) {
            let span = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&id) = self.encoder.get(span) {
                out.push(id as i32);
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(s) = self.special_by_id.get(&id) {
            return s.as_bytes().to_vec();
        }
        self.decoder.get(id as usize).cloned().unwrap_or_default()
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            if id >= 0 {
                buf.extend_from_slice(&self.decode_token_bytes(id as u32));
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallMsg>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallMsg {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_function_type")]
    pub r#type: String,
    pub function: ToolCallFn,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallFn {
    pub name: String,
    pub arguments: String,
}

fn extract_text_content(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for it in items {
                if let Some(t) = it.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Render OpenAI messages + tools into Qwen3/Qwen4 ChatML format.
pub fn format_chat_prompt(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    enable_thinking: bool,
) -> String {
    let mut out = String::new();

    // Merge system message + tools declaration (Qwen ChatML convention).
    let mut sys_text = String::new();
    let mut start_idx = 0;
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_text = extract_text_content(&first.content);
            start_idx = 1;
        }
    }

    if let Some(tools) = tools {
        if !tools.is_empty() {
            if !sys_text.is_empty() {
                sys_text.push_str("\n\n");
            }
            sys_text.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools {
                if let Ok(s) = serde_json::to_string(t) {
                    sys_text.push_str(&s);
                    sys_text.push('\n');
                }
            }
            sys_text.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
    }

    if !sys_text.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(&sys_text);
        out.push_str("<|im_end|>\n");
    }

    let mut i = start_idx;
    while i < messages.len() {
        let m = &messages[i];
        match m.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&extract_text_content(&m.content));
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                let text = extract_text_content(&m.content);
                if !text.is_empty() {
                    out.push_str(&text);
                }
                if let Some(tcs) = &m.tool_calls {
                    for tc in tcs {
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        let args_val: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or_else(|_| serde_json::Value::String(tc.function.arguments.clone()));
                        let obj = serde_json::json!({
                            "name": tc.function.name,
                            "arguments": args_val
                        });
                        out.push_str("<tool_call>\n");
                        out.push_str(&obj.to_string());
                        out.push_str("\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                // Group consecutive tool responses into one user turn as Qwen expects.
                out.push_str("<|im_start|>user");
                while i < messages.len() && messages[i].role == "tool" {
                    out.push_str("\n<tool_response>\n");
                    out.push_str(&extract_text_content(&messages[i].content));
                    out.push_str("\n</tool_response>");
                    i += 1;
                }
                out.push_str("<|im_end|>\n");
                continue;
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&extract_text_content(&m.content));
                out.push_str("<|im_end|>\n");
            }
        }
        i += 1;
    }

    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    } else {
        out.push_str("<think>\n");
    }
    out
}

/// Parse `<tool_call>...</tool_call>` blocks from completed assistant text.
/// Supports both JSON (`{"name": ..., "arguments": ...}`) and Qwen3.5/Qwen4 XML
/// (`<function=name><parameter=key>val</parameter></function>`) formats.
#[allow(dead_code)]
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCallMsg>) {
    parse_tool_calls_with_schema(text, None)
}

/// Schema-aware variant of `parse_tool_calls`: preserves string-typed XML parameters
/// verbatim (preventing `"123"`, `"true"`, or `"[1,2]"` from being coerced into non-string
/// JSON values) and recovers XML tool calls even when `</tool_call>` is omitted at EOS.
pub fn parse_tool_calls_with_schema(
    text: &str,
    tools: Option<&[serde_json::Value]>,
) -> (String, Vec<ToolCallMsg>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if let Some((name, args)) =
                parse_json_tool_call(body).or_else(|| parse_xml_tool_call(body, tools))
            {
                idx += 1;
                calls.push(ToolCallMsg {
                    id: format!("call_mmlx_{idx}"),
                    r#type: "function".to_string(),
                    function: ToolCallFn {
                        name,
                        arguments: args,
                    },
                });
            }
            rest = &after[end + "</tool_call>".len()..];
        } else if let Some(fn_end) = after.find("</function>") {
            // Model omitted closing `</tool_call>` at EOS after a complete `</function>`.
            let body = after[..fn_end + "</function>".len()].trim();
            if let Some((name, args)) = parse_xml_tool_call(body, tools) {
                idx += 1;
                calls.push(ToolCallMsg {
                    id: format!("call_mmlx_{idx}"),
                    r#type: "function".to_string(),
                    function: ToolCallFn {
                        name,
                        arguments: args,
                    },
                });
                rest = &after[fn_end + "</function>".len()..];
            } else {
                clean.push_str(&rest[start..]);
                rest = "";
                break;
            }
        } else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn parse_json_tool_call(body: &str) -> Option<(String, String)> {
    let trimmed = body.trim();
    let json_str = if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest.split_once('\n').map(|(_, after)| after).unwrap_or(rest);
        rest.strip_suffix("```").unwrap_or(rest).trim()
    } else {
        trimmed
    };
    let val = serde_json::from_str::<serde_json::Value>(json_str).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let args = match val.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "{}".to_string(),
    };
    Some((name, args))
}

fn schema_param_is_string(
    tools: Option<&[serde_json::Value]>,
    fn_name: &str,
    param_key: &str,
) -> bool {
    let Some(tools) = tools else {
        return false;
    };
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        if f.get("name").and_then(|v| v.as_str()) != Some(fn_name) {
            continue;
        }
        let Some(prop) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(param_key))
        else {
            return false;
        };
        if let Some(ty) = prop.get("type").and_then(|v| v.as_str()) {
            return ty == "string";
        }
        if let Some(arr) = prop.get("type").and_then(|v| v.as_array()) {
            return arr.iter().any(|v| v.as_str() == Some("string"))
                && !arr.iter().any(|v| {
                    matches!(
                        v.as_str(),
                        Some("integer") | Some("number") | Some("boolean") | Some("object") | Some("array")
                    )
                });
        }
    }
    false
}

fn parse_xml_tool_call(
    body: &str,
    tools: Option<&[serde_json::Value]>,
) -> Option<(String, String)> {
    let fn_start = body.find("<function=")?;
    let after_tag = &body[fn_start + "<function=".len()..];
    let gt = after_tag.find('>')?;
    let name = after_tag[..gt].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let fn_body = &after_tag[gt + 1..];
    let fn_body = match fn_body.find("</function>") {
        Some(end) => &fn_body[..end],
        None => fn_body,
    };
    let mut args = serde_json::Map::new();
    let mut cur = fn_body;
    while let Some(p_start) = cur.find("<parameter=") {
        let after_p = &cur[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else { break };
        let key = after_p[..p_gt].trim().to_string();
        let val_start = &after_p[p_gt + 1..];
        let Some(p_end) = val_start.find("</parameter>") else { break };
        let raw_val = &val_start[..p_end];
        let val_str = raw_val.strip_prefix('\n').unwrap_or(raw_val);
        let val_str = val_str.strip_suffix('\n').unwrap_or(val_str);
        let parsed = if schema_param_is_string(tools, &name, &key) {
            serde_json::Value::String(val_str.to_string())
        } else {
            serde_json::from_str::<serde_json::Value>(val_str)
                .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()))
        };
        if !key.is_empty() {
            args.insert(key, parsed);
        }
        cur = &val_start[p_end + "</parameter>".len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_formats_thinking_off_and_tools() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: serde_json::json!("Hi"),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let p_off = format_chat_prompt(&msgs, None, false);
        assert!(p_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let p_on = format_chat_prompt(&msgs, None, true);
        assert!(p_on.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn parses_tool_calls_cleanly() {
        let raw = "Checking file.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "Checking file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, "{\"path\":\"a.rs\"}");

        let fenced = "<tool_call>\n```json\n{\"name\": \"read\", \"arguments\": {\"path\": \"b.rs\"}}\n```\n</tool_call>";
        let (fenced_text, fenced_calls) = parse_tool_calls(fenced);
        assert!(fenced_text.is_empty());
        assert_eq!(fenced_calls.len(), 1);
        assert_eq!(fenced_calls[0].function.name, "read");
        assert_eq!(fenced_calls[0].function.arguments, "{\"path\":\"b.rs\"}");
    }

    #[test]
    fn parses_multiple_and_malformed_tool_calls() {
        let raw = "Start\n<tool_call>{\"name\":\"a\",\"arguments\":{\"x\":1}}</tool_call>\
                   <tool_call>not json</tool_call>\
                   <tool_call>{\"name\":\"b\",\"arguments\":\"raw\"}</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "Start");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        assert_eq!(calls[1].function.arguments, "raw");
    }

    #[test]
    fn parses_qwen4_xml_tool_calls() {
        let raw = "I'll read the file.\n<tool_call>\n<function=read>\n<parameter=path>\nsecret.txt\n</parameter>\n<parameter=limit>20</parameter>\n</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "I'll read the file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read");
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["path"], "secret.txt");
        assert_eq!(parsed["limit"], 20);
    }

    #[test]
    fn xml_tool_call_respects_string_schema_and_recovers_unclosed_tag() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "count": { "type": "integer" }
                    }
                }
            }
        })];
        let raw = "<tool_call>\n<function=edit>\n<parameter=old_string>123</parameter>\n<parameter=new_string>true</parameter>\n<parameter=count>2</parameter>\n</function>";
        let (text, calls) = parse_tool_calls_with_schema(raw, Some(&tools));
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["old_string"], serde_json::json!("123"));
        assert_eq!(parsed["new_string"], serde_json::json!("true"));
        assert_eq!(parsed["count"], serde_json::json!(2));
    }

    #[test]
    fn chatml_groups_consecutive_tool_responses_and_multimodal_text() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: serde_json::json!("Be brief."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([{"type": "text", "text": "Merhaba dünya"}]),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("res1"),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("t1".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("res2"),
                tool_calls: None,
                tool_call_id: Some("c2".into()),
                name: Some("t2".into()),
            },
        ];
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "t1"}})];
        let prompt = format_chat_prompt(&msgs, Some(&tools), false);
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("Merhaba dünya"));
        // Consecutive tool messages share a single `<|im_start|>user` turn.
        assert!(prompt.contains("<|im_start|>user\n<tool_response>\nres1\n</tool_response>\n<tool_response>\nres2\n</tool_response><|im_end|>"));
    }
}

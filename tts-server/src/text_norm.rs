use std::collections::HashMap;
use std::path::Path;

/// Load a JSON pronunciation dictionary (`{ "原词": "同音读法" }`) from disk.
pub fn load_pronunciations_file(path: &Path) -> anyhow::Result<HashMap<String, String>> {
    let raw = std::fs::read_to_string(path)?;
    let map: HashMap<String, String> = serde_json::from_str(&raw)?;
    Ok(map)
}

/// Apply pronunciation overrides to `text` before sending to the TTS model.
///
/// Precedence (highest to lowest):
/// 1. Explicit inline ruby overrides: `{display|spoken}` -> `spoken`
///    (e.g. `{单于|善玉}`, `{重|崇}铸`, `{阿房宫|阿旁宫}`).
///    Text inside an inline override is protected from subsequent dictionary replacements.
/// 2. Request-level `request_map` dictionary (longest-key-first matching).
/// 3. Server-level `global_map` dictionary (longest-key-first matching).
pub fn apply_pronunciations(
    text: &str,
    global_map: &HashMap<String, String>,
    request_map: Option<&HashMap<String, String>>,
) -> String {
    // Build merged dictionary (request overrides global) sorted by key length desc.
    let mut merged: Vec<(&str, &str)> = Vec::new();
    let has_dict = !global_map.is_empty() || request_map.is_some_and(|m| !m.is_empty());
    if has_dict {
        let mut combined: HashMap<&str, &str> = HashMap::new();
        for (k, v) in global_map {
            if !k.is_empty() {
                combined.insert(k.as_str(), v.as_str());
            }
        }
        if let Some(req) = request_map {
            for (k, v) in req {
                if !k.is_empty() {
                    combined.insert(k.as_str(), v.as_str());
                }
            }
        }
        merged = combined.into_iter().collect();
        merged.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
    }

    // Parse `{display|spoken}` inline tags and apply dictionary only to plain segments.
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(open_idx) = rest.find('{') {
        let before = &rest[..open_idx];
        if !before.is_empty() {
            out.push_str(&apply_dict_segment(before, &merged));
        }

        let after_open = &rest[open_idx + 1..];
        if let Some(close_rel) = after_open.find('}') {
            let inside = &after_open[..close_rel];
            if let Some(pipe_idx) = inside.find('|') {
                let spoken = &inside[pipe_idx + 1..];
                out.push_str(spoken);
                rest = &after_open[close_rel + 1..];
                continue;
            }
        }

        // Not a valid `{display|spoken}` tag — keep literal `{` and advance.
        out.push('{');
        rest = after_open;
    }

    if !rest.is_empty() {
        out.push_str(&apply_dict_segment(rest, &merged));
    }

    out
}

fn apply_dict_segment(segment: &str, sorted_dict: &[(&str, &str)]) -> String {
    if sorted_dict.is_empty() {
        return segment.to_string();
    }

    let mut out = String::with_capacity(segment.len());
    let mut i = 0;
    let bytes = segment.as_bytes();
    while i < bytes.len() {
        let slice = &segment[i..];
        let mut matched = false;
        for &(k, v) in sorted_dict {
            if slice.starts_with(k) {
                out.push_str(v);
                i += k.len();
                matched = true;
                break;
            }
        }
        if !matched {
            let ch = slice.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_override_replaces_and_preserves_plain_braces() {
        let global = HashMap::new();
        let res = apply_pronunciations(
            "今夜{重|崇}铸{阿房宫|阿旁宫}，保留{普通括号}。",
            &global,
            None,
        );
        assert_eq!(res, "今夜崇铸阿旁宫，保留{普通括号}。");
    }

    #[test]
    fn dictionary_longest_match_and_request_override() {
        let mut global = HashMap::new();
        global.insert("重".into(), "中".into());
        global.insert("重铸".into(), "崇铸".into());
        global.insert("单于".into(), "善玉".into());

        let mut req = HashMap::new();
        req.insert("单于".into(), "禅于".into());

        // Longest match "重铸" wins over "重"; request map overrides global "单于";
        // explicit inline `{重|仲}` is not re-replaced by dictionary.
        let res = apply_pronunciations(
            "单于下令重铸，又说{重|仲}要。",
            &global,
            Some(&req),
        );
        assert_eq!(res, "禅于下令崇铸，又说仲要。");
    }
}

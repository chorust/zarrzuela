use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let catalog_root = manifest_dir.join("../../catalog");
    let root_file = catalog_root.join("catalog.json");

    if !root_file.is_file() {
        panic!("bundled STAC catalog not found at {}", root_file.display());
    }
    println!("cargo:rerun-if-changed={}", root_file.display());

    let root_raw = fs::read_to_string(&root_file)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", root_file.display()));

    let child_hrefs = extract_child_hrefs(&root_raw);
    if child_hrefs.is_empty() {
        panic!("bundled catalog {} declares no child collection links", root_file.display());
    }

    let mut generated = String::new();
    let canon_root = root_file
        .canonicalize()
        .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", root_file.display()));

    generated.push_str(&format!(
        "pub const EMBEDDED_CATALOG_JSON: &str = include_str!({:?});\n",
        canon_root.to_string_lossy()
    ));
    generated.push_str("pub const EMBEDDED_COLLECTIONS: &[(&str, &str)] = &[\n");

    for href in child_hrefs {
        if href.contains("://") || href.starts_with('/') || href.contains('\\') || href.contains("..") {
            panic!("bundled catalog child link '{href}' is not a safe relative path");
        }
        let clean = href.strip_prefix("./").unwrap_or(&href);
        let child_path = catalog_root.join(clean);
        if !child_path.is_file() {
            panic!(
                "bundled collection linked from catalog.json not found at {}",
                child_path.display()
            );
        }
        let canon_child = child_path
            .canonicalize()
            .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", child_path.display()));
        println!("cargo:rerun-if-changed={}", canon_child.display());
        generated.push_str(&format!(
            "    ({:?}, include_str!({:?})),\n",
            href,
            canon_child.to_string_lossy()
        ));
    }
    generated.push_str("];\n");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let out_path = Path::new(&out_dir).join("embedded_catalog.rs");
    fs::write(&out_path, generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}

/// Minimal pure-std extractor for `"href"` values in link objects whose `"rel"` is `"child"`.
/// Full STAC validation (including duplicate-key rejection) runs in `catalog.rs` at load time.
fn extract_child_hrefs(json: &str) -> Vec<String> {
    let mut hrefs = Vec::new();
    let Some(links_pos) = json.find("\"links\"") else {
        return hrefs;
    };
    let after_links = &json[links_pos..];
    let Some(arr_start) = after_links.find('[') else {
        return hrefs;
    };
    let mut depth = 0usize;
    let mut obj_start: Option<usize> = None;
    let bytes = after_links.as_bytes();
    let mut in_str = false;
    let mut escape = false;

    for i in arr_start..bytes.len() {
        let b = bytes[i];
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' => depth += 1,
            b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
            b'{' if depth == 1 => obj_start = Some(i),
            b'}' if depth == 1 => {
                if let Some(start) = obj_start.take() {
                    let obj_str = &after_links[start..=i];
                    if extract_json_string_field(obj_str, "rel").as_deref() == Some("child")
                        && let Some(href) = extract_json_string_field(obj_str, "href")
                    {
                        hrefs.push(href);
                    }
                }
            }
            _ => {}
        }
    }
    hrefs
}

fn extract_json_string_field(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = obj.find(&needle)?;
    let rest = obj[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => {
                let esc = chars.next()?;
                out.push(esc);
            }
            _ => out.push(c),
        }
    }
    None
}

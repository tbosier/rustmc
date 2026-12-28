//! Model JSON whose expressions nest deeply.
//!
//! `mu = mu + b * "x"` in a loop nests one operation per term, and each
//! operation is one or two levels of JSON. serde_json stops at 128 levels by
//! default, because it parses by recursion and text can be hostile. Here the
//! nesting is counted before the text is parsed, refused above a fixed limit,
//! and parsed on a stack sized for the count when it is past the default.
use super::*;

/// Nesting a model or fit artifact can need: two levels for each operation of
/// the deepest expression, and room for the objects and lists around it.
const MAX_JSON_DEPTH: usize = 2 * MAX_EXPRESSION_DEPTH + 16;
/// Nesting serde_json parses with its own limit in place.
const DEFAULT_JSON_DEPTH: usize = 127;
/// Stack for each level of nesting. On x86-64 the deepest cases in
/// `tests/deep_models.rs` pass with 1 KB a level in a release build and 2 KB in
/// a debug one, and overflow with 256 bytes and 1 KB. An untouched page of a
/// stack costs address space, not memory.
const STACK_PER_LEVEL: usize = 8 << 10;

/// The deepest nesting of lists and objects in `text`. For text that is not
/// JSON, at least the depth a parser reaches before it finds that out.
fn json_depth(text: &str) -> usize {
    let (mut depth, mut deepest) = (0usize, 0usize);
    let mut in_string = false;
    let mut bytes = text.bytes();
    while let Some(byte) = bytes.next() {
        match byte {
            b'"' => in_string = !in_string,
            b'\\' if in_string => {
                bytes.next();
            }
            b'[' | b'{' if !in_string => {
                depth += 1;
                deepest = deepest.max(depth);
            }
            b']' | b'}' if !in_string => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    deepest
}

/// Run `work`, which recurses once for each of `levels` levels of JSON, on a
/// stack that holds them: this one up to serde_json's default nesting, and
/// otherwise a thread's of its own.
fn with_stack_for<T: Send>(
    levels: usize,
    work: impl FnOnce() -> ModelResult<T> + Send,
) -> ModelResult<T> {
    if levels <= DEFAULT_JSON_DEPTH {
        return work();
    }
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size((1 << 20) + levels * STACK_PER_LEVEL)
            .spawn_scoped(scope, work)
            .map_err(|error| {
                ModelError::invalid(format!("no stack for {levels} levels of JSON: {error}"))
            })?
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Parse text nested past serde_json's own limit. It is read as a stream
/// because the reader for text in memory scans the text from its start to give
/// an error its line and column, and does so again for every list and object the
/// error passes on its way out.
fn parse_deep<T: serde::de::DeserializeOwned>(text: &str) -> serde_json::Result<T> {
    let mut deserializer = serde_json::Deserializer::from_reader(text.as_bytes());
    deserializer.disable_recursion_limit();
    let value = T::deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

/// Parse an artifact and `check` it, refusing nesting no artifact can need.
/// What `check` refuses is dropped on the stack that parsed it.
pub(super) fn read<T: serde::de::DeserializeOwned + Send>(
    text: &str,
    check: impl FnOnce(&T) -> ModelResult<()> + Send,
) -> ModelResult<T> {
    let levels = json_depth(text);
    if levels > MAX_JSON_DEPTH {
        return Err(ModelError::invalid(format!(
            "JSON is nested {levels} levels deep; the limit is {MAX_JSON_DEPTH}"
        )));
    }
    with_stack_for(levels, || {
        let value = if levels <= DEFAULT_JSON_DEPTH {
            serde_json::from_str(text)
        } else {
            parse_deep(text)
        }
        .map_err(|error| ModelError::invalid(error.to_string()))?;
        check(&value)?;
        Ok(value)
    })
}

/// Write an artifact holding `definition`.
pub(super) fn write<T: serde::Serialize + Sync>(
    value: &T,
    definition: &ModelSpec,
) -> ModelResult<String> {
    definition.validate_depth()?;
    let depth = definition.expressions().map(MuExpr::depth).max();
    with_stack_for(2 * depth.unwrap_or(0) + 16, || {
        serde_json::to_string(value).map_err(|error| ModelError::invalid(error.to_string()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_depth_counts_brackets_outside_strings() {
        for (text, depth) in [
            ("1", 0),
            ("[]", 1),
            (r#"{"a":[1,{"b":[]}],"c":{}}"#, 4),
            (r#"["[[[[", "\"[[", "\\"]"#, 1),
            (r#"["\\", [["\\\"["]]]"#, 3),
            ("]]]][[", 2),
            ("\"[[[", 0),
        ] {
            assert_eq!(json_depth(text), depth, "{text}");
        }
    }
}

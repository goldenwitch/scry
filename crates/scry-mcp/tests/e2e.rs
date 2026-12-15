//! End-to-end validation through the MCP stdio boundary.

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

#[test]
#[allow(clippy::too_many_lines)]
fn mcp_drives_the_library_from_add_through_gone() -> Result<(), Box<dyn std::error::Error>> {
    let directory = scratch_directory()?;
    let source = directory.join("source.md");
    // Large enough to cross the production passage microbatch boundary while
    // remaining a deterministic local fixture.
    let source_text = (0..900)
        .map(|line| format!("Paragraph {line}: the tide pool holds anemones and limpets."))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&source, source_text)?;
    let other = directory.join("other.md");
    let other_text = (0..40)
        .map(|line| format!("Paragraph {line}: the locomotive raises boiler pressure."))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&other, other_text)?;
    let preflight = directory.join("preflight.md");
    fs::write(&preflight, "this must not be indexed")?;
    let missing = directory.join("missing.md");
    let not_text = directory.join("picture.bin");
    fs::write(&not_text, [0xff, 0xfe, 0x00, 0x80])?;
    let source_path = source
        .to_str()
        .ok_or_else(|| io::Error::other("source path was not UTF-8"))?
        .to_owned();
    let other_path = other
        .to_str()
        .ok_or_else(|| io::Error::other("other path was not UTF-8"))?
        .to_owned();
    let duplicate_path = directory
        .join(".")
        .join("source.md")
        .to_str()
        .ok_or_else(|| io::Error::other("duplicate path was not UTF-8"))?
        .to_owned();
    let preflight_path = preflight
        .to_str()
        .ok_or_else(|| io::Error::other("preflight path was not UTF-8"))?
        .to_owned();
    let missing_path = missing
        .to_str()
        .ok_or_else(|| io::Error::other("missing path was not UTF-8"))?
        .to_owned();
    let not_text_path = not_text
        .to_str()
        .ok_or_else(|| io::Error::other("non-text path was not UTF-8"))?
        .to_owned();
    let store_path = directory.join("corpus.redb");
    let cache_path = std::env::temp_dir().join("scry-model-cache");

    let store_path = store_path
        .to_str()
        .ok_or_else(|| io::Error::other("store path was not UTF-8"))?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_scry-mcp"))
        .args(["--store", store_path, "--cache"])
        .arg(&cache_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("MCP stdin was not available"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("MCP stdout was not available"))?;
    let mut output = BufReader::new(stdout);

    let initialized = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "scry-mcp-e2e", "version": "0.1.0" },
            },
        }),
    )?;
    assert_eq!(
        initialized
            .get("result")
            .and_then(|result| result.get("protocolVersion"))
            .and_then(Value::as_str),
        Some("2025-06-18")
    );
    notification(
        &mut input,
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }),
    )?;

    let malformed_handle = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "provenance",
                "arguments": {
                    "handle": {
                        "origin": &source_path,
                        "start": 2,
                        "end": 1,
                        "digest": "0000000000000000000000000000000000000000000000000000000000000000",
                    },
                },
            },
        }),
    )?;
    assert_eq!(
        malformed_handle
            .get("result")
            .and_then(|result| result.get("isError")),
        Some(&json!(true))
    );
    assert_eq!(
        structured(&malformed_handle)?
            .get("error")
            .and_then(|error| error.get("kind"))
            .and_then(Value::as_str),
        Some("invalid_input")
    );

    let listed = request(
        &mut input,
        &mut output,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
    )?;
    let tools = listed
        .get("result")
        .and_then(|result| result.get("tools"))
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("tools/list returned no tools"))?;
    let names = tools
        .iter()
        .filter_map(|tool| tool.get("name"))
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        vec![
            "add",
            "delete",
            "search",
            "neighbours",
            "provenance",
            "list"
        ]
    );

    let add_tool = tools
        .iter()
        .find(|tool| tool.get("name") == Some(&json!("add")))
        .ok_or_else(|| io::Error::other("tools/list returned no add tool"))?;
    assert_eq!(
        add_tool.get("inputSchema"),
        Some(&json!({
            "type": "object",
            "properties": {
                "origins": {
                    "type": "array",
                    "items": { "type": "string" },
                },
                "ttl_seconds": { "type": "integer", "minimum": 0 },
            },
            "required": ["origins", "ttl_seconds"],
            "additionalProperties": false,
        }))
    );

    let empty = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "add",
                "arguments": { "origins": [], "ttl_seconds": 0 },
            },
        }),
    )?;
    assert_eq!(
        empty.get("result").and_then(|result| result.get("isError")),
        Some(&json!(false))
    );
    assert_eq!(
        structured(&empty)?,
        &json!({ "status": "complete", "items": [] })
    );

    let invalid = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "add",
                "arguments": { "origins": [&preflight_path, ""], "ttl_seconds": 3600 },
            },
        }),
    )?;
    assert_eq!(
        invalid
            .get("result")
            .and_then(|result| result.get("isError")),
        Some(&json!(true))
    );
    assert_eq!(
        structured(&invalid)?
            .get("error")
            .and_then(|error| error.get("kind"))
            .and_then(Value::as_str),
        Some("invalid_input")
    );

    let preflight_search = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": { "query": "must not be indexed", "count": 3 },
            },
        }),
    )?;
    assert!(
        structured(&preflight_search)?
            .get("hits")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
    );

    let added = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "add",
                "arguments": {
                    "origins": [&other_path, &duplicate_path, &source_path],
                    "ttl_seconds": 3600,
                },
            },
        }),
    )?;
    assert_eq!(
        added.get("result").and_then(|result| result.get("isError")),
        Some(&json!(false))
    );
    let added_items = structured(&added)?
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("batch add returned no items"))?;
    assert_eq!(added_items.len(), 2);
    let reported_origins = added_items
        .iter()
        .map(|item| {
            item.get("origin")
                .and_then(Value::as_str)
                .ok_or_else(|| io::Error::other("add item returned no origin"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut expected_origins = vec![source_path.as_str(), other_path.as_str()];
    expected_origins.sort_unstable();
    assert_eq!(reported_origins, expected_origins);
    assert!(
        added_items
            .iter()
            .all(|item| item.get("status") == Some(&json!("upserted")))
    );

    let mixed = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "add",
                "arguments": {
                    "origins": [&source_path, &not_text_path, &missing_path],
                    "ttl_seconds": 3600,
                },
            },
        }),
    )?;
    assert_eq!(
        mixed.get("result").and_then(|result| result.get("isError")),
        Some(&json!(false))
    );
    assert_eq!(structured(&mixed)?.get("status"), Some(&json!("complete")));
    let mixed_items = structured(&mixed)?
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("mixed add returned no items"))?;
    assert_eq!(mixed_items.len(), 3);
    let status_for = |origin: &str| {
        mixed_items
            .iter()
            .find(|item| item.get("origin").and_then(Value::as_str) == Some(origin))
            .and_then(|item| item.get("status"))
            .and_then(Value::as_str)
    };
    assert_eq!(status_for(&source_path), Some("upserted"));
    assert_eq!(status_for(&not_text_path), Some("refused"));
    assert_eq!(status_for(&missing_path), Some("refused"));
    assert!(mixed_items.iter().any(|item| {
        item.get("origin").and_then(Value::as_str) == Some(&not_text_path)
            && item.get("error").and_then(|error| error.get("kind")) == Some(&json!("not_text"))
    }));

    let searched = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": { "query": "what lives in the tide pool", "count": 3 },
            },
        }),
    )?;
    let hits = structured(&searched)?
        .get("hits")
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("search returned no hit list"))?;
    let handle = hits
        .first()
        .and_then(|hit| hit.get("passage"))
        .and_then(|passage| passage.get("handle"))
        .cloned()
        .ok_or_else(|| io::Error::other("search returned no handle"))?;
    assert!(hits.iter().any(|hit| {
        hit.get("passage")
            .and_then(|passage| passage.get("handle"))
            .and_then(|handle| handle.get("origin"))
            .and_then(Value::as_str)
            == Some(&source_path)
    }));
    let other_search = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": { "query": "locomotive boiler pressure", "count": 3 },
            },
        }),
    )?;
    assert!(
        structured(&other_search)?
            .get("hits")
            .and_then(Value::as_array)
            .is_some_and(|hits| {
                hits.iter().any(|hit| {
                    hit.get("passage")
                        .and_then(|passage| passage.get("handle"))
                        .and_then(|handle| handle.get("origin"))
                        .and_then(Value::as_str)
                        == Some(&other_path)
                })
            })
    );

    let traced = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "provenance", "arguments": { "handle": handle } },
        }),
    )?;
    assert_eq!(
        structured(&traced)?
            .get("chunk")
            .and_then(|chunk| chunk.get("origin"))
            .and_then(Value::as_str),
        Some(source_path.as_str())
    );

    let widened = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "neighbours",
                "arguments": { "handle": handle, "count": 2 },
            },
        }),
    )?;
    let passages = structured(&widened)?
        .get("passages")
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("neighbours returned no passage list"))?;
    assert!(!passages.is_empty());

    let deleted = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "delete", "arguments": { "origin": source_path } },
        }),
    )?;
    assert_eq!(structured(&deleted)?, &json!({}));

    let gone = request(
        &mut input,
        &mut output,
        json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": { "name": "provenance", "arguments": { "handle": handle } },
        }),
    )?;
    assert_eq!(
        gone.get("result").and_then(|result| result.get("isError")),
        Some(&json!(true))
    );
    assert_eq!(
        structured(&gone)?
            .get("error")
            .and_then(|error| error.get("kind"))
            .and_then(Value::as_str),
        Some("gone")
    );

    drop(input);
    let status = child.wait()?;
    assert!(status.success());
    fs::remove_dir_all(directory)?;
    Ok(())
}

/// `list` over the real process: an empty corpus, then fresh, expired and
/// several origins at once, and evidence that listing neither fetches nor
/// writes.
#[test]
#[allow(clippy::too_many_lines)]
fn mcp_lists_held_origins_and_their_freshness() -> Result<(), Box<dyn std::error::Error>> {
    let directory = scratch_directory()?;
    let fresh = directory.join("fresh.md");
    fs::write(&fresh, "The heron waits in the shallows for a fish.")?;
    let expiring = directory.join("expiring.md");
    fs::write(&expiring, "The kettle whistles when the water boils.")?;
    let third = directory.join("third.md");
    fs::write(&third, "The orchard is pruned before the buds open.")?;
    let fresh_path = utf8(&fresh)?;
    let expiring_path = utf8(&expiring)?;
    let third_path = utf8(&third)?;
    let store = directory.join("corpus.redb");
    let mut session = Session::start(&store)?;

    let listed = session.tools()?;
    let list_tool = listed
        .iter()
        .find(|tool| tool.get("name") == Some(&json!("list")))
        .ok_or_else(|| io::Error::other("tools/list returned no list tool"))?;
    assert_eq!(
        list_tool.get("inputSchema"),
        Some(&json!({
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": false,
        }))
    );
    assert_eq!(
        list_tool
            .get("annotations")
            .and_then(|annotations| annotations.get("readOnlyHint")),
        Some(&json!(true))
    );
    let output_schema = list_tool
        .get("outputSchema")
        .ok_or_else(|| io::Error::other("list advertised no output schema"))?;
    assert_eq!(output_schema.get("required"), Some(&json!(["items"])));
    assert_eq!(
        output_schema
            .pointer("/properties/items/items/required")
            .cloned(),
        Some(json!(["origin", "fetched_at", "ttl_seconds", "expired"]))
    );

    // An empty corpus lists as nothing, with or without an argument object.
    let empty = session.call("list", json!({}))?;
    assert_eq!(is_error(&empty), Some(false));
    assert_eq!(structured(&empty)?, &json!({ "items": [] }));
    let bare_id = session.next_id();
    let bare = session.request(json!({
        "jsonrpc": "2.0",
        "id": bare_id,
        "method": "tools/call",
        "params": { "name": "list" },
    }))?;
    assert_eq!(structured(&bare)?, &json!({ "items": [] }));

    // list takes no arguments, and says so rather than ignoring one.
    let extra = session.call("list", json!({ "origin": &fresh_path }))?;
    assert_eq!(is_error(&extra), Some(true));
    assert_eq!(
        structured(&extra)?
            .pointer("/error/kind")
            .and_then(Value::as_str),
        Some("invalid_input")
    );

    // One fresh origin.
    let added = session.call(
        "add",
        json!({ "origins": [&fresh_path], "ttl_seconds": 3600 }),
    )?;
    assert_eq!(structured(&added)?.get("status"), Some(&json!("complete")));
    let one = session.call("list", json!({}))?;
    let one_items = items(&one)?;
    assert_eq!(one_items.len(), 1);
    let fresh_item = one_items
        .first()
        .ok_or_else(|| io::Error::other("list returned no item"))?;
    assert_eq!(fresh_item.get("origin"), Some(&json!(fresh_path)));
    assert_eq!(fresh_item.get("ttl_seconds"), Some(&json!(3600)));
    assert_eq!(fresh_item.get("expired"), Some(&json!(false)));
    let fresh_fetched_at = fresh_item
        .get("fetched_at")
        .cloned()
        .ok_or_else(|| io::Error::other("list item had no fetched_at"))?;
    assert!(
        fresh_fetched_at
            .get("unix_seconds")
            .and_then(Value::as_u64)
            .is_some_and(|seconds| seconds > 0)
    );
    assert!(
        fresh_fetched_at
            .get("nanoseconds")
            .and_then(Value::as_u64)
            .is_some_and(|nanoseconds| nanoseconds < 1_000_000_000)
    );

    // An origin added with a ttl of zero has expired by the time it is listed,
    // and a third origin shows the listing is in canonical order across them
    // all, whatever order they were added in.
    let more = session.call(
        "add",
        json!({ "origins": [&third_path, &expiring_path], "ttl_seconds": 0 }),
    )?;
    assert_eq!(structured(&more)?.get("status"), Some(&json!("complete")));
    let many = session.call("list", json!({}))?;
    assert_eq!(is_error(&many), Some(false));
    let many_items = items(&many)?;
    let origins = many_items
        .iter()
        .map(|item| item.get("origin").and_then(Value::as_str))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| io::Error::other("a list item had no origin"))?;
    let mut expected = vec![
        fresh_path.as_str(),
        expiring_path.as_str(),
        third_path.as_str(),
    ];
    expected.sort_unstable();
    assert_eq!(origins, expected);
    let item_for = |origin: &str| {
        many_items
            .iter()
            .find(|item| item.get("origin").and_then(Value::as_str) == Some(origin))
            .cloned()
    };
    let expired_item =
        item_for(&expiring_path).ok_or_else(|| io::Error::other("expiring origin not listed"))?;
    assert_eq!(expired_item.get("ttl_seconds"), Some(&json!(0)));
    assert_eq!(expired_item.get("expired"), Some(&json!(true)));
    assert_eq!(
        item_for(&third_path).and_then(|item| item.get("expired").cloned()),
        Some(json!(true))
    );
    // Listing did not refresh the fresh origin: its fetch time is unchanged.
    assert_eq!(
        item_for(&fresh_path).and_then(|item| item.get("fetched_at").cloned()),
        Some(fresh_fetched_at.clone())
    );
    assert_eq!(
        item_for(&fresh_path).and_then(|item| item.get("expired").cloned()),
        Some(json!(false))
    );

    // Listing contacts no origin and writes nothing: with the source files
    // gone, the answer is the same and the store's bytes do not change.
    fs::remove_file(&fresh)?;
    fs::remove_file(&expiring)?;
    fs::remove_file(&third)?;
    let before = fs::read(&store)?;
    let again = session.call("list", json!({}))?;
    let after = fs::read(&store)?;
    assert_eq!(before, after);
    assert_eq!(structured(&again)?, structured(&many)?);

    // A deleted origin leaves the listing.
    let deleted = session.call("delete", json!({ "origin": &expiring_path }))?;
    assert_eq!(structured(&deleted)?, &json!({}));
    let remaining = session.call("list", json!({}))?;
    let remaining_origins = items(&remaining)?
        .iter()
        .filter_map(|item| item.get("origin").and_then(Value::as_str))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let mut expected = vec![fresh_path, third_path];
    expected.sort_unstable();
    assert_eq!(remaining_origins, expected);

    session.finish()?;
    fs::remove_dir_all(directory)?;
    Ok(())
}

/// A spawned `scry-mcp` that has completed initialization.
struct Session {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u64,
}

impl Session {
    fn start(store: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let cache_path = std::env::temp_dir().join("scry-model-cache");
        let mut child = Command::new(env!("CARGO_BIN_EXE_scry-mcp"))
            .arg("--store")
            .arg(store)
            .arg("--cache")
            .arg(&cache_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("MCP stdin was not available"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("MCP stdout was not available"))?;
        let mut session = Self {
            child,
            input,
            output: BufReader::new(stdout),
            id: 0,
        };
        let id = session.next_id();
        let initialized = session.request(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "scry-mcp-e2e", "version": "0.1.0" },
            },
        }))?;
        assert_eq!(
            initialized.pointer("/result/protocolVersion"),
            Some(&json!("2025-06-18"))
        );
        notification(
            &mut session.input,
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )?;
        Ok(session)
    }

    fn next_id(&mut self) -> u64 {
        self.id += 1;
        self.id
    }

    fn request(&mut self, message: Value) -> Result<Value, Box<dyn std::error::Error>> {
        request(&mut self.input, &mut self.output, message)
    }

    fn tools(&mut self) -> Result<Vec<Value>, Box<dyn std::error::Error>> {
        let id = self.next_id();
        let listed = self.request(json!({ "jsonrpc": "2.0", "id": id, "method": "tools/list" }))?;
        listed
            .pointer("/result/tools")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| io::Error::other("tools/list returned no tools").into())
    }

    #[allow(clippy::needless_pass_by_value)]
    fn call(&mut self, name: &str, arguments: Value) -> Result<Value, Box<dyn std::error::Error>> {
        let id = self.next_id();
        self.request(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        }))
    }

    fn finish(self) -> Result<(), Box<dyn std::error::Error>> {
        let Self {
            mut child, input, ..
        } = self;
        drop(input);
        let status = child.wait()?;
        assert!(status.success());
        Ok(())
    }
}

fn utf8(path: &Path) -> io::Result<String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| io::Error::other("path was not UTF-8"))
}

fn is_error(response: &Value) -> Option<bool> {
    response.pointer("/result/isError").and_then(Value::as_bool)
}

fn items(response: &Value) -> Result<&Vec<Value>, Box<dyn std::error::Error>> {
    structured(response)?
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| io::Error::other("list returned no items").into())
}

fn scratch_directory() -> io::Result<PathBuf> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let directory =
        std::env::temp_dir().join(format!("scry-mcp-e2e-{}-{timestamp}", std::process::id()));
    fs::create_dir_all(&directory)?;
    Ok(directory)
}

#[allow(clippy::needless_pass_by_value)]
fn request<W: Write, R: BufRead>(
    input: &mut W,
    output: &mut R,
    message: Value,
) -> Result<Value, Box<dyn std::error::Error>> {
    let encoded = serde_json::to_string(&message)?;
    writeln!(input, "{encoded}")?;
    input.flush()?;
    let mut line = String::new();
    output.read_line(&mut line)?;
    if line.is_empty() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "MCP closed stdout").into());
    }
    Ok(serde_json::from_str(&line)?)
}

#[allow(clippy::needless_pass_by_value)]
fn notification<W: Write>(input: &mut W, message: Value) -> io::Result<()> {
    let encoded = serde_json::to_string(&message).map_err(io::Error::other)?;
    writeln!(input, "{encoded}")?;
    input.flush()
}

fn structured(response: &Value) -> Result<&Value, Box<dyn std::error::Error>> {
    response
        .get("result")
        .and_then(|result| result.get("structuredContent"))
        .ok_or_else(|| io::Error::other("MCP response had no structured content").into())
}

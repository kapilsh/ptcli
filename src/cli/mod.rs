//! The command line. `torchcli perf` asks about profiler traces and `torchcli mem`
//! about memory snapshots; leave the word out and the file says which.

mod mem;
mod perf;
mod ui;

use std::ffi::{OsStr, OsString};
use std::path::Path;

use anyhow::{Result, bail};
use clap::{Command, CommandFactory, Parser, Subcommand};
use serde_json::Value;
use torchcli::source::{self, Kind};

use ui::{ColorChoice, Ui};

const ABOUT: &str = "PyTorch profiler traces and CUDA memory snapshots in the terminal: what is slow, what holds the memory, and why.";
const LONG_ABOUT: &str = "PyTorch profiler traces and CUDA memory snapshots in the terminal: what is slow, what
holds the memory, and why.

Start with `torchcli FILE`: the summary of a trace or a snapshot, whichever it is.
`torchcli perf` has the commands for traces and `torchcli mem` those for snapshots.
That word can be left out of any command that names a file: `torchcli tui FILE`.

Every command takes --json, and prints no colour or bars when piped.";

#[derive(Parser)]
#[command(name = "torchcli", version, about = ABOUT, long_about = LONG_ABOUT, max_term_width = 100)]
struct Cli {
    #[command(subcommand)]
    tool: Tool,
    /// Print JSON: every number, sizes in bytes and times in microseconds
    #[arg(long, global = true)]
    json: bool,
    /// When to use colour
    #[arg(long, global = true, value_enum, default_value_t = ColorChoice::Auto)]
    color: ColorChoice,
}

#[derive(Subcommand)]
enum Tool {
    /// Profiler traces (Kineto JSON, cuspy .pftrace): where the time went, and why
    #[command(subcommand, long_about = perf::LONG_ABOUT)]
    Perf(perf::Cmd),
    /// CUDA memory snapshots: what is holding the memory, and why
    #[command(subcommand, long_about = mem::LONG_ABOUT)]
    Mem(mem::Cmd),
}

pub fn main() -> Result<()> {
    let mut argv: Vec<OsString> = std::env::args_os().collect();
    let cmd = command();
    route(&cmd, &mut argv)?;
    let cli = <Cli as clap::FromArgMatches>::from_arg_matches(&cmd.get_matches_from(argv)).unwrap_or_else(|e| e.exit());
    let out = Out { ui: Ui::new(cli.color), json: cli.json };
    match cli.tool {
        Tool::Perf(c) => perf::run(&out, c),
        Tool::Mem(c) => mem::run(&out, c),
    }
}

/// The arguments clap reads, with every command of both groups listed in --help.
fn command() -> Command {
    let cmd = Cli::command();
    let mut list = String::new();
    for g in cmd.get_subcommands() {
        list.push_str(&format!("{}torchcli {}:\n", if list.is_empty() { "" } else { "\n" }, g.get_name()));
        for c in g.get_subcommands().filter(|c| !c.is_hide_set()) {
            let mut line = format!("  {:<12}", c.get_name());
            for word in c.get_about().unwrap_or_default().to_string().split(' ') {
                if line.chars().count() + word.chars().count() >= 100 {
                    list.push_str(&line);
                    line = format!("\n{:14}", "");
                }
                line.push(' ');
                line.push_str(word);
            }
            list.push_str(&line);
            list.push('\n');
        }
    }
    cmd.override_usage("torchcli FILE [OPTIONS]\n       torchcli [perf|mem] COMMAND FILE [OPTIONS]").after_help(list)
}

/// Puts in what may be left out: `perf` or `mem`, which the file says, and `summary`,
/// which a file with no command before it means.
fn route(cmd: &Command, argv: &mut Vec<OsString>) -> Result<()> {
    let Some(at) = first_word(argv, 1) else { return Ok(()) };
    if argv[at] == "help" {
        return Ok(());
    }
    if cmd.find_subcommand(&argv[at]).is_none() {
        argv.insert(at, group_of(cmd, &argv[at..])?.into());
    }
    let group = cmd.find_subcommand(&argv[at]).unwrap();
    if let Some(w) = first_word(argv, at + 1)
        && argv[w] != "help"
        && group.find_subcommand(&argv[w]).is_none()
        && (is_file(&argv[w]) || looks_like_a_path(&argv[w]))
    {
        argv.insert(w, "summary".into());
    }
    Ok(())
}

/// Where the first argument that is not an option is, from `from` on.
fn first_word(argv: &[OsString], from: usize) -> Option<usize> {
    let mut i = from;
    while i < argv.len() {
        if argv[i] == "--color" {
            i += 1; // and its value
        } else if argv[i] == "-" || !argv[i].as_encoded_bytes().starts_with(b"-") {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_file(a: &OsStr) -> bool {
    a == "-" || std::fs::metadata(a).is_ok_and(|m| !m.is_dir())
}

fn looks_like_a_path(a: &OsStr) -> bool {
    a.as_encoded_bytes().iter().any(|c| matches!(c, b'.' | b'/'))
}

/// The group the arguments are for: what the first file among them holds, or with no
/// file, the only group that has the command.
fn group_of(cmd: &Command, args: &[OsString]) -> Result<&'static str> {
    let name = |k| match k {
        Kind::Trace => "perf",
        Kind::Snapshot => "mem",
    };
    let mut unsure = None;
    for a in args.iter().filter(|a| is_file(a)) {
        match source::peek(Path::new(a)).map_err(|e| at_path(Path::new(a), e))? {
            Some(k) => return Ok(name(k)),
            None => unsure = unsure.or(Some(a)),
        }
    }
    let word = args[0].to_string_lossy();
    if let Some(a) = unsure {
        let a = Path::new(a);
        // An empty, damaged or zipped file has a better reason than that.
        source::read(a).map_err(|e| at_path(a, e))?;
        bail!(
            "{}: its start does not say whether it is a profiler trace or a memory snapshot. If you know, say so: `torchcli perf` or `torchcli mem`",
            a.display()
        );
    }
    let groups: Vec<&Command> = cmd.get_subcommands().filter(|g| g.find_subcommand(&args[0]).is_some()).collect();
    match groups[..] {
        [g] => Ok(if g.get_name() == "perf" { "perf" } else { "mem" }),
        [] if looks_like_a_path(&args[0]) => bail!("{word}: no such file"),
        [] => bail!("'{word}' is neither a command nor a file (see torchcli --help)"),
        _ => bail!("`{word}` needs a file, or say which you mean: `torchcli perf {word}` or `torchcli mem {word}`"),
    }
}

fn at_path(path: &Path, e: anyhow::Error) -> anyhow::Error {
    anyhow::anyhow!("{}: {e:#}", path.display())
}

/// How to print, for every command.
pub struct Out {
    pub ui: Ui,
    pub json: bool,
}

impl Out {
    pub fn print_json(&self, v: &Value) -> Result<()> {
        println!("{}", serde_json::to_string_pretty(v)?);
        Ok(())
    }
}

/// The file as a command line argument, for the commands findings point at.
pub fn arg(path: &Path) -> String {
    let s = path.display().to_string();
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-+:@".contains(c)) { s } else { format!("'{}'", s.replace('\'', "'\\''")) }
}

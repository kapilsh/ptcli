#![allow(clippy::type_complexity, clippy::needless_range_loop, clippy::too_many_arguments, clippy::unnecessary_sort_by)]

mod cli;

fn main() {
    // Rust ignores SIGPIPE, so `torchcli ... | head` would end in a panic from println!.
    // End quietly instead, as other command line tools do.
    // SAFETY: this sets a default, before there is any other thread.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    if let Err(e) = cli::main() {
        let tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
        let tag = if tty { "\x1b[1;31merror:\x1b[0m" } else { "error:" };
        eprintln!("{tag} {e:#}");
        std::process::exit(2);
    }
}

mod setup;

use std::env;
use std::fs;
use std::io::Read;
use std::net::UdpSocket;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

const BUILD: &str = "llama-b13267";
const TARGET: &str = "Qwen3.5-9B-IQ4_XS.gguf";
const DRAFT: &str = "qwen3.5-9b-dflash2-d2t131k-Q4_K_M.gguf";
const PORT: &str = "8080";

const HELP: &str = "qwen-fast: Qwen3.5-9B with DFlash2 speculative decoding on llama.cpp

  qwen-fast              start on this computer only, web UI on http://127.0.0.1:8080
  qwen-fast --setup      download llama.cpp and the models (about 7 GB), checked by sha256
  qwen-fast --remote     also reachable from the network, protected by an API key
  qwen-fast --show-key   print the API key
  qwen-fast --new-key    make a new API key

Everything else is passed on to llama-server, for example: qwen-fast -c 16384";

struct Paths {
    bin: PathBuf,
    target: PathBuf,
    draft: PathBuf,
}

fn home() -> PathBuf {
    match env::var_os("HOME") {
        Some(h) if !h.is_empty() => PathBuf::from(h),
        _ => {
            eprintln!("qwen-fast: HOME is not set");
            exit(1);
        }
    }
}

fn paths() -> Paths {
    if let Some(dir) = env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        let bin = dir.join(BUILD);
        if bin.join("llama-server").is_file() {
            let models = dir.join("models");
            return Paths { bin, target: models.join(TARGET), draft: models.join(DRAFT) };
        }
    }
    let home = home();
    let models = home.join(".lmstudio/models");
    Paths {
        bin: home.join(".local/opt/llama.cpp").join(BUILD),
        target: models.join("unsloth/Qwen3.5-9B-GGUF").join(TARGET),
        draft: models.join("oneiron-dev/Qwen3.5-9B-DFlash2-GGUF").join(DRAFT),
    }
}

fn new_key() -> String {
    let mut buf = [0u8; 24];
    fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .unwrap_or_else(|e| {
            eprintln!("qwen-fast: no randomness: {e}");
            exit(1);
        });
    let hex: String = buf.iter().map(|b| format!("{b:02x}")).collect();
    format!("sk-qwen-{hex}")
}

fn key_file(regen: bool) -> (PathBuf, String) {
    let dir = home().join(".config/qwen-fast");
    let file = dir.join("api-key");
    if !regen {
        if let Ok(s) = fs::read_to_string(&file) {
            if let Some(k) = s.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')) {
                return (file, k.to_string());
            }
        }
    }
    let key = new_key();
    let ok = fs::create_dir_all(&dir)
        .and_then(|_| fs::write(&file, format!("{key}\n")))
        .and_then(|_| fs::set_permissions(&file, fs::Permissions::from_mode(0o600)));
    if let Err(e) = ok {
        eprintln!("qwen-fast: cannot write {}: {e}", file.display());
        exit(1);
    }
    (file, key)
}

fn lan_ip() -> Option<String> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("192.168.0.1:9").ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

fn tailscale_ip() -> Option<String> {
    let out = Command::new("tailscale").args(["ip", "-4"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()?.lines().next().map(|l| l.trim().to_string())
}

const VRAM_MARGIN: u32 = 64;
const CONTEXTS: &[(u32, u32)] = &[(49152, 7423), (40960, 7221), (32768, 7019), (24576, 6819), (16384, 6615), (8192, 6417)];

fn free_vram() -> Option<u32> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.lines().next()?.trim().parse().ok()
}

fn context_for(free: u32) -> Option<u32> {
    CONTEXTS.iter().find(|(_, need)| free >= need + VRAM_MARGIN).map(|(c, _)| *c)
}

fn pick_context() -> u32 {
    let largest = CONTEXTS[0].0;
    if !cfg!(target_os = "linux") {
        return largest;
    }
    let Some(free) = free_vram() else {
        return largest;
    };
    match context_for(free) {
        Some(c) => {
            if c < largest {
                eprintln!("qwen-fast: {free} MiB VRAM free, using {}K context (close other programs for up to {}K)", c / 1024, largest / 1024);
            }
            c
        }
        None => {
            let smallest = CONTEXTS[CONTEXTS.len() - 1].0;
            eprintln!("qwen-fast: only {free} MiB VRAM free, this will probably not fit. Trying {}K context", smallest / 1024);
            smallest
        }
    }
}

fn main() {
    let mut remote = false;
    let mut regen = false;
    let mut show = false;
    let mut extra = Vec::new();
    for a in env::args().skip(1) {
        match a.as_str() {
            "--remote" => remote = true,
            "--new-key" => regen = true,
            "--show-key" => show = true,
            "--setup" => {
                setup::run(&paths());
                return;
            }
            "--help" | "-h" => {
                println!("{HELP}");
                return;
            }
            _ => extra.push(a),
        }
    }
    if show || (regen && !remote) {
        let (file, key) = key_file(regen);
        println!("{key}\n({})", file.display());
        return;
    }

    let Paths { bin, target, draft } = paths();
    let server = bin.join("llama-server");
    for f in [&server, &target, &draft] {
        if !f.is_file() {
            eprintln!("qwen-fast: missing {}", f.display());
            eprintln!("run this once to download everything: qwen-fast --setup");
            exit(1);
        }
    }
    let own_context = extra.iter().any(|a| a == "-c" || a == "--ctx-size" || a.starts_with("--ctx-size="));
    let context = if own_context { CONTEXTS[0].0 } else { pick_context() }.to_string();
    let ubatch = if cfg!(target_os = "macos") { "512" } else { "64" };
    let mut cmd = Command::new(&server);
    if cfg!(target_os = "linux") {
        cmd.env("LD_LIBRARY_PATH", &bin);
    }
    cmd.arg("-m").arg(&target)
        .arg("-md").arg(&draft)
        .args(["-ngl", "99", "-ngld", "99", "-fa", "on", "-np", "1", "-fit", "off"])
        .args(["-c", context.as_str(), "-ub", ubatch, "-ctk", "q8_0", "-ctv", "q8_0"])
        .args(["-bs", "--poll", "0"])
        .args(["--jinja", "--spec-type", "draft-dflash2"])
        .args(["--spec-draft-n-max", "7", "--spec-draft-sampling", "probabilistic"])
        .args(["--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"])
        .args(["--port", PORT]);
    if remote {
        let (file, key) = key_file(regen);
        cmd.args(["--host", "0.0.0.0"]).arg("--api-key-file").arg(&file);
        eprintln!("qwen-fast remote mode");
        if let Some(ip) = lan_ip() {
            eprintln!("  home wifi : http://{ip}:{PORT}/v1");
        }
        if let Some(ip) = tailscale_ip() {
            eprintln!("  tailscale : http://{ip}:{PORT}/v1");
        }
        eprintln!("  api key   : {key}");
        eprintln!("  model     : qwen (any name works)");
    } else {
        cmd.args(["--host", "127.0.0.1"]);
    }
    let err = cmd.args(&extra).exec();
    eprintln!("qwen-fast: could not start llama-server: {err}");
    exit(1);
}

#[cfg(test)]
mod tests {
    use super::context_for;

    #[test]
    fn context_follows_free_vram() {
        assert_eq!(context_for(24000), Some(49152));
        assert_eq!(context_for(7487), Some(49152));
        assert_eq!(context_for(7486), Some(40960));
        assert_eq!(context_for(7103), Some(32768));
        assert_eq!(context_for(6481), Some(8192));
        assert_eq!(context_for(6480), None);
    }
}

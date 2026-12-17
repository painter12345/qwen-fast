use std::fs;
use std::path::{Path, PathBuf};
use std::process::{exit, Command, Stdio};

use crate::{Paths, BUILD, DRAFT, TARGET};

const LLAMA_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13267/";
const TARGET_URL: &str =
    "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/";
const DRAFT_URL: &str =
    "https://huggingface.co/oneiron-dev/Qwen3.5-9B-DFlash2-GGUF/resolve/28a8bbe7dad23426bf5bed8b678487b5828df971/";

struct Item {
    name: &'static str,
    size: u64,
    sha256: &'static str,
}

const METAL: &[Item] = &[Item {
    name: "llama-b13267-bin-macos-arm64.tar.gz",
    size: 17542556,
    sha256: "8823f4d9c70b8e69e51c86d361a7050bfa9a2b04d5ea2565f43e1757c8833a47",
}];

const CUDA13: &[Item] = &[
    Item {
        name: "llama-b13267-bin-ubuntu-cuda-13.5-x64.tar.gz",
        size: 247251414,
        sha256: "276e014ac70abcb4de09f2cf2be302ba784911424f1c4057e1987d9e2d2d40a3",
    },
    Item {
        name: "cudart-llama-b13267-bin-ubuntu-cuda-13.5-x64.tar.gz",
        size: 444080210,
        sha256: "0d6aa71eb1e595373cc00582fc288c68aa9f93c2792f7b4c159a9f66e11ec02f",
    },
];

const CUDA12: &[Item] = &[
    Item {
        name: "llama-b13267-bin-ubuntu-cuda-12.8-x64.tar.gz",
        size: 253497289,
        sha256: "2c64fd81bf43be3a8902f193ca27b7204bec60620b3e994f67da275e094fff14",
    },
    Item {
        name: "cudart-llama-b13267-bin-ubuntu-cuda-12.8-x64.tar.gz",
        size: 594373576,
        sha256: "b873166d8ef37bc512b7276a36ab03a702847a8319c2b4bce1983b3dd22d3ef2",
    },
];

const TARGET_ITEM: Item = Item {
    name: TARGET,
    size: 5168653536,
    sha256: "7e918aeca06c52bcb528ea6b04b4ec957e75ee8c0a73138854c0dfcf371ea429",
};

const DRAFT_ITEM: Item = Item {
    name: DRAFT,
    size: 1170204480,
    sha256: "18277123955f2e0d4a2f51f7b671aea2955f42a6c2aa695d572c99eaa7d282d3",
};

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("qwen-fast: {msg}");
    exit(1);
}

fn output(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).stdin(Stdio::null()).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn engine() -> &'static [Item] {
    if cfg!(target_os = "macos") {
        if !cfg!(target_arch = "aarch64") {
            fail("Intel Macs are not supported, llama.cpp only ships this build for Apple Silicon");
        }
        let mem = output("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(gb) = mem.map(|b| b >> 30) {
            println!("Mac with {gb} GB memory");
            if gb < 16 {
                println!("warning: 16 GB or more is recommended, the model needs about 7.5 GB for itself");
            }
        }
        return METAL;
    }
    if !cfg!(target_arch = "x86_64") {
        fail("on Linux only x86_64 is supported");
    }
    let query = ["--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader,nounits"];
    let Some(text) = output("nvidia-smi", &query) else {
        fail("no NVIDIA GPU found (nvidia-smi did not answer)");
    };
    let f: Vec<&str> = text.lines().next().unwrap_or("").split(',').map(str::trim).collect();
    if f.len() < 4 {
        fail(format!("unexpected nvidia-smi answer: {}", text.trim()));
    }
    let cc: f32 = f[1].parse().unwrap_or(0.0);
    let driver: u32 = f[2].split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let vram: u32 = f[3].parse().unwrap_or(0);
    println!("{} with {vram} MiB VRAM, driver {}", f[0], f[2]);
    if vram < 8000 {
        println!("warning: the default settings need about 7.5 GB of VRAM");
    }
    if cc >= 7.5 && driver >= 580 {
        CUDA13
    } else {
        CUDA12
    }
}

fn sha256(file: &Path) -> String {
    for (program, args) in [("sha256sum", &[][..]), ("shasum", &["-a", "256"][..])] {
        if let Ok(out) = Command::new(program).args(args).arg(file).output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(hash) = text.split_whitespace().next() {
                    return hash.trim_start_matches('\\').to_string();
                }
            }
        }
    }
    fail("neither sha256sum nor shasum works, cannot check the downloads");
}

fn size(file: &Path) -> u64 {
    fs::metadata(file).map(|m| m.len()).unwrap_or(0)
}

fn fetch(base: &str, item: &Item, dest: &Path) {
    if dest.is_file() {
        println!("checking {}", item.name);
        if size(dest) == item.size && sha256(dest) == item.sha256 {
            println!("  already there");
            return;
        }
        fail(format!("{} is a different file, move it away and run --setup again", dest.display()));
    }
    let dir = dest.parent().unwrap_or(Path::new("."));
    if let Err(e) = fs::create_dir_all(dir) {
        fail(format!("cannot create {}: {e}", dir.display()));
    }
    let part = dir.join(format!("{}.part", item.name));
    if size(&part) > item.size {
        let _ = fs::remove_file(&part);
    }
    if size(&part) < item.size {
        println!("downloading {} ({:.2} GB)", item.name, item.size as f64 / 1e9);
        let done = Command::new("curl")
            .args(["-fL", "--progress-bar", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o"])
            .arg(&part)
            .arg(format!("{base}{}", item.name))
            .status();
        match done {
            Ok(s) if s.success() => {}
            Ok(_) => fail("download stopped, run --setup again to continue where it left off"),
            Err(e) => fail(format!("could not start curl: {e}")),
        }
    }
    println!("checking {}", item.name);
    if size(&part) != item.size || sha256(&part) != item.sha256 {
        let _ = fs::remove_file(&part);
        fail(format!("{} arrived damaged and was deleted, run --setup again", item.name));
    }
    if let Err(e) = fs::rename(&part, dest) {
        fail(format!("cannot write {}: {e}", dest.display()));
    }
}

fn install_engine(bin: &Path) {
    if bin.join("llama-server").is_file() {
        println!("llama.cpp is already there");
        return;
    }
    if bin.exists() {
        fail(format!("{} exists but has no llama-server, move it away and run --setup again", bin.display()));
    }
    let items = engine();
    let root = bin.parent().unwrap_or(Path::new("."));
    let stage = root.join(format!(".{BUILD}.part"));
    let _ = fs::remove_dir_all(&stage);
    if let Err(e) = fs::create_dir_all(&stage) {
        fail(format!("cannot create {}: {e}", stage.display()));
    }
    let archives: Vec<PathBuf> = items.iter().map(|i| root.join(i.name)).collect();
    for (item, archive) in items.iter().zip(&archives) {
        fetch(LLAMA_URL, item, archive);
        println!("unpacking {}", item.name);
        let done = Command::new("tar").arg("-xzf").arg(archive).arg("-C").arg(&stage).args(["--strip-components", "1"]).status();
        if !done.map(|s| s.success()).unwrap_or(false) {
            fail(format!("could not unpack {}", archive.display()));
        }
    }
    if let Err(e) = fs::rename(&stage, bin) {
        fail(format!("cannot write {}: {e}", bin.display()));
    }
    for archive in &archives {
        let _ = fs::remove_file(archive);
    }
}

pub fn run(p: &Paths) {
    install_engine(&p.bin);
    fetch(TARGET_URL, &TARGET_ITEM, &p.target);
    fetch(DRAFT_URL, &DRAFT_ITEM, &p.draft);
    println!("\nready, start it with: qwen-fast");
}

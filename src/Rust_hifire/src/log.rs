// 轻量日志：带时间戳的控制台输出 + 内存环形缓冲（供 GUI 客户端实时查看）
use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_LINES: usize = 400;

fn log_ring() -> &'static Mutex<VecDeque<String>> {
    static RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)))
}

fn push_ring(line: String) {
    if let Ok(mut buf) = log_ring().lock() {
        if buf.len() >= MAX_LOG_LINES {
            buf.pop_front();
        }
        buf.push_back(line);
    }
}

pub fn recent_logs() -> Vec<String> {
    log_ring()
        .lock()
        .map(|buf| buf.iter().cloned().collect())
        .unwrap_or_default()
}

pub fn clear_logs() {
    if let Ok(mut buf) = log_ring().lock() {
        buf.clear();
    }
}

fn now_ts() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let h = d.as_secs() / 3600 % 24;
    let m = d.as_secs() / 60 % 60;
    let s = d.as_secs() % 60;
    format!("{h:02}:{m:02}:{s:02}.{:03}", d.subsec_millis())
}

pub fn info(msg: &str) {
    let line = format!("[{}] {}", now_ts(), msg);
    println!("{line}");
    let _ = std::io::stdout().flush();
    push_ring(line);
}

pub fn warn(msg: &str) {
    let line = format!("[{}] WARN {}", now_ts(), msg);
    println!("{line}");
    let _ = std::io::stdout().flush();
    push_ring(line);
}

pub fn error(msg: &str) {
    let line = format!("[{}] ERROR {}", now_ts(), msg);
    eprintln!("{line}");
    let _ = std::io::stderr().flush();
    push_ring(line);
}

pub fn trace_sync(msg: &str) {
    info(msg);
}

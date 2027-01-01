// server_onnx_rs — Rust 版 HifiSampler 服务器（onnxruntime 推理）
// 用法：
//   server_onnx_rs.exe            → HTTP 服务器（127.0.0.1:8572，兼容 UTAU resampler 协议）
//   server_onnx_rs.exe "<args>"   → 命令行直接渲染（参数格式与 HTTP POST 相同）
use std::time::Instant;

use e2s_engine::{log, Engine};

fn main() {
    log::info("server_onnx_rs starting");

    let engine = match Engine::init(None) {
        Ok(e) => e,
        Err(e) => {
            log::error(&format!("engine init failed: {e}"));
            std::process::exit(1);
        }
    };

    // 命令行直跑模式
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        let input = args.join(" ");
        match engine.render_request(&input) {
            Ok(msg) => log::info(&format!("Success: {msg}")),
            Err(e) => {
                log::error(&format!("render failed: {e}"));
                std::process::exit(1);
            }
        }
        return;
    }

    // HTTP 服务器（8572 端口，仅绑定本地回环地址，与客户端一致且避免防火墙弹窗）
    let server = tiny_http::Server::http("127.0.0.1:8572").expect("failed to bind 127.0.0.1:8572");
    log::info("Listening on http://127.0.0.1:8572");
    for request in server.incoming_requests() {
        let result = match request.method() {
            &tiny_http::Method::Get => {
                request.respond(tiny_http::Response::from_string("Server Ready").with_status_code(200))
            }
            &tiny_http::Method::Post => {
                let mut content = String::new();
                let mut request = request;
                let read_ok = request.as_reader().read_to_string(&mut content).is_ok();
                if !read_ok {
                    log::warn("failed to read request body");
                    request.respond(tiny_http::Response::from_string("Failed to read body").with_status_code(400))
                } else {
                    log::info(&format!("received: {content}"));
                    let t0 = Instant::now();
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        engine.render_request(&content)
                    }));
                    let response = match result {
                        Ok(Ok(msg)) => {
                            log::info(&format!("render OK in {:.1}s: {msg}", t0.elapsed().as_secs_f32()));
                            tiny_http::Response::from_string(format!("Success: {msg}")).with_status_code(200)
                        }
                        Ok(Err(e)) => {
                            log::error(&format!("render failed in {:.1}s: {e}", t0.elapsed().as_secs_f32()));
                            tiny_http::Response::from_string(format!("Error: {e}")).with_status_code(500)
                        }
                        Err(_) => {
                            log::error(&format!("render panicked in {:.1}s (internal bug)", t0.elapsed().as_secs_f32()));
                            tiny_http::Response::from_string("Error: internal panic").with_status_code(500)
                        }
                    };
                    request.respond(response)
                }
            }
            _ => request.respond(tiny_http::Response::from_string("Method not allowed").with_status_code(405)),
        };
        if let Err(e) = result {
            log::error(&format!("respond failed: {e}"));
        }
    }
}

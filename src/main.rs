use std::process::{self, Child, Command, Stdio, exit};
use std::io::{BufReader, Read, Write};

use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader as TokioBufReader};
use reqwest::Client;
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::env;
use tokio::time::{Duration, timeout};

const HISTORY_LEN: usize = 10;

/* GOOD result, limited usage */
// const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash-preview:generateContent?key=";
// const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent?key=";
// const AI_CHAT_INTERVAL: u64 = 20; // Second interval for traffic control

/* BAD result, plenty usage for test */
const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models/gemma-3-27b-it:generateContent?key=";
const AI_CHAT_INTERVAL: u64 = 0; // Second interval for traffic control

struct CrashSession {
	child: Child,
}

fn consume_crash_output(reader: &mut BufReader<&mut std::process::ChildStdout>) -> String {
        let mut output: Vec<u8> = Vec::new();
	let mut buffer = [0; 512];
	loop {
		buffer.fill(0);
		let n = reader.read(&mut buffer).unwrap();
		if n == 0 {
			break;
		}

		output.extend(buffer.into_iter().filter(|&b| b != 0));
		
		if output.windows(6).any(|w| w == b"crash>") {
			break;
		}
	}

	String::from_utf8(output).unwrap()
}

impl CrashSession {
	pub fn new(crash: &str, vmcore: &str, vmlinux: &str) -> Self {
		let mut child = Command::new(crash)
			.arg(vmcore)
			.arg(vmlinux)
			.stdin(Stdio::piped())
			.stdout(Stdio::piped())
			.spawn()
			.expect("failed to start crash");

		_ = consume_crash_output(&mut BufReader::new(
			child.stdout.as_mut().unwrap()));

		CrashSession {child}
	}

	pub fn exec(&mut self, cmd: &str) -> String {
		let stdin = self.child.stdin.as_mut().unwrap();
		let stdout = self.child.stdout.as_mut().unwrap();

		stdin.write_all(format!("{}\n", cmd).as_bytes()).unwrap_or_else(|e| {
			println!("Fail call crash utility: {}", e);
			process::exit(1);
		});

		consume_crash_output(&mut BufReader::new(stdout))
	}
}

fn truncate(s: &str, max: usize) -> String {
	if s.len() > max {
		s[..max].to_string()
	} else {
		s.to_string()
	}
}

fn refresh_AI_chat_history(history: &mut Vec<AI_History>, cmd: &String, summary: &String) {
	if history.len() >= HISTORY_LEN {
		history.remove(0);
	}
	history.push(AI_History{
		crash_cmd: cmd.to_string(),
		summary_resp: summary.to_string()
	});
}

fn build_context(history: &Vec<AI_History>) -> String {
	let mut out = String::new();

	for i in 0..history.len() {
		out.push_str(&format!("No{}, cmd: `{}`, clue: {}\n",
			i + 1, history[i].crash_cmd, history[i].summary_resp));
	}
	out
}

#[derive(Deserialize)]
struct GeminiResponse {
	candidates: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
	content: Content,
}

#[derive(Deserialize)]
struct Content {
	parts: Vec<Part>,
}

#[derive(Deserialize)]
struct Part {
	text: String,
}

async fn call_gemini(prompt: &str) -> AI_Response {
	let client = Client::new();

	let url = format!("{}{}", GEMINI_URL,
			env::var("GEMINI_API_KEY").unwrap());

	let body = json!({
		"contents": [{
			"parts": [{"text": prompt}]
		}]
	});

	let text: String = loop {
		let resp = client.post(&url)
			.json(&body)
			.send()
			.await;

		let text = match resp {
			Ok(r) => match r.text().await {
				Ok(t) => t,
				Err(_) => "Failed to read response".to_string(),
			},
			Err(_) => "Request failed".to_string(),
		};

		if text.contains("RESOURCE_EXHAUSTED") {
			println!("Reached free plan limit");
			process::exit(1);
		}

		std::thread::sleep(std::time::Duration::from_secs(AI_CHAT_INTERVAL));

		if !text.contains("Please try again later.") {
			break text;
		}
	};

	let gemini_response :GeminiResponse = serde_json::from_str(&text).unwrap();

	let response_text = gemini_response.candidates[0].content.parts[0].text.trim();

	let json_str = if response_text.starts_with("```") {
			response_text
			.trim_start_matches("```json")
			.trim_start_matches("```")
			.trim_end_matches("```")
			.trim()
		} else {
			response_text
		};

	return serde_json::from_str(json_str).unwrap();
}

async fn analyze(history: &Vec<AI_History>, cmd: &String, output: String) -> AI_Response {
	let context = build_context(history);
	let prompt = format!(
		"You are a Linux kernel debugging expert using crash
		utility for kernel analysis. You have tried the following crash
		cmds and got clues from each one: {}.\n Now crash cmd {} gives
		output {}.\n Continue analyze root cause. Remember, you need to
		provide 3 fields: 1) original analysis; 2) summary of the original
		analysis; 3) one crash cmd you want to try next. Also you need to
		organize your response in pure json string as {{complete_resp: field 1,
		summary_resp: field 2, next_cmd_to_try: field 3}}. Please stop if
		you believe you have finished root cause analysis by putting cmd quit
		into next_cmd_to_try field of your json response.",
		context, cmd, output
	);

	call_gemini(&prompt).await
}

#[derive(Deserialize)]
#[derive(Serialize)]
struct Request {
	cmd: String
}

#[derive(Serialize)]
struct Response {
	result: String
}

#[derive(Deserialize)]
struct AI_Response {
	complete_resp: String,
	summary_resp: String,
	next_cmd_to_try: String,
}

#[derive(Clone)]
struct AI_History {
	crash_cmd: String,
	summary_resp: String,
}

#[tokio::main]
async fn main() {
	let args: Vec<String> = env::args().collect();
	assert!(args.len() == 4, "Usage: crash-wrapper <crash> <vmcore> <vmlinux>");

	_ = match env::var("GEMINI_API_KEY") {
		Ok(r) => r,
		Err(_) => {
			println!("export GEMINI_API_KEY=<your key>");
			exit(1);
		}
	};

	let listener = TcpListener::bind("127.0.0.1:4000").await.unwrap();
	println!("Server listening on 4000");

	let crash = Arc::new(Mutex::new(CrashSession::new(
		&args[1],
		&args[2],
		&args[3])));

	loop {
		let (socket, _) = listener.accept().await.unwrap();

		let crash = Arc::clone(&crash);

		tokio::spawn(async move {
			let (r, mut w) = socket.into_split();
			let mut reader = TokioBufReader::new(r);

			let mut line = String::new();
			let mut history: Vec<AI_History> = Vec::new();

			reader.read_line(&mut line).await.unwrap();

			loop {
				let req: Request = match serde_json::from_str(&line) {
					Ok(r) => r,
					Err(_) => {
						let _ = w.write_all(b"{\"result\":\"invalid json\"}\n").await;
						line.clear();
						reader.read_line(&mut line).await.unwrap();
						continue;
					}
				};
				line.clear();

				let crash_outputs = {
					let mut crash_guard = crash.lock().unwrap();
					crash_guard.exec(&req.cmd)
				};

				if req.cmd.contains("quit") {
					_ = w.write_all(b"QUIT\n").await;
					std::process::exit(0);
				}

				println!("crash cmd: {}\ncrash output: {}", req.cmd, crash_outputs);

				let rai = analyze(&history, &req.cmd, 
					truncate(&crash_outputs, 5000)).await;

				refresh_AI_chat_history(&mut history, &req.cmd, &rai.summary_resp);

				_ = timeout(Duration::from_millis(100), reader.read_line(&mut line)).await;
			
				if line.len() == 0 {
					line = serde_json::to_string(&Request{cmd: rai.next_cmd_to_try}).unwrap() + "\n";
				}

				let resp = serde_json::to_string(
					&Response{result: format!("cmd: `{}` ", req.cmd) + &rai.complete_resp})
					.unwrap() + "\n";
				_ = w.write_all(resp.as_bytes()).await;
			}
		});
	}
}
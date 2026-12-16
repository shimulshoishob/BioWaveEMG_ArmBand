//! Wi-Fi control plane of the ESP32 firmware (mouse_controller.ControlProtocol):
//! `CHALLENGE` -> `CHALLENGE|<nonce>`, then `CMD|<nonce>|<payload...>|<hmac>` -> `ACK|...` or `ERR|...`.

use biowave_core::bwim_protocol::sign_message;
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::time::Duration;

pub const WIFI_CONTROL_PORT: u16 = 5001;
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

fn send_and_receive(message: &str, target: IpAddr) -> Result<String, String> {
    let sock = UdpSocket::bind(("0.0.0.0", 0)).map_err(|e| e.to_string())?;
    sock.set_read_timeout(Some(CONTROL_TIMEOUT)).map_err(|e| e.to_string())?;
    sock.send_to(message.as_bytes(), SocketAddr::new(target, WIFI_CONTROL_PORT))
        .map_err(|e| format!("send to {target}: {e}"))?;
    let mut buf = [0u8; 2048];
    let (n, _) = sock.recv_from(&mut buf).map_err(|e| format!("no reply from {target}: {e}"))?;
    Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
}

fn challenge(target: IpAddr) -> Result<String, String> {
    let resp = send_and_receive("CHALLENGE", target)?;
    let parts: Vec<&str> = resp.trim().split('|').collect();
    if parts.len() != 2 || parts[0] != "CHALLENGE" {
        return Err("Device did not return a valid challenge.".into());
    }
    Ok(parts[1].to_string())
}

pub fn authenticated_command(target: IpAddr, secret: &str, command: &str, payload: &[String]) -> Result<Vec<String>, String> {
    if secret.is_empty() {
        return Err("Device access key is required.".into());
    }
    let nonce = challenge(target)?;
    let mut signed = vec![command.to_string(), nonce.clone()];
    signed.extend(payload.iter().cloned());
    let auth = sign_message(secret, &signed);
    signed.push(auth);
    let resp = send_and_receive(&signed.join("|"), target)?;
    let parts: Vec<String> = resp.trim().split('|').map(str::to_string).collect();
    match parts.first().map(String::as_str) {
        Some("ACK") => Ok(parts[1..].to_vec()),
        Some("ERR") => Err(format!("Device rejected command: {}", parts.get(1).map_or("UNKNOWN", |s| s.as_str()))),
        Some("") | None => Err("Device returned an empty response.".into()),
        _ => Err("Unexpected device acknowledgement.".into()),
    }
}

/// The local address the OS would use to reach `target` (get_local_ip_for_target).
pub fn local_ip_for(target: IpAddr) -> Result<IpAddr, String> {
    let probe = UdpSocket::bind(("0.0.0.0", 0)).map_err(|e| e.to_string())?;
    probe.connect(SocketAddr::new(target, 1)).map_err(|e| e.to_string())?;
    Ok(probe.local_addr().map_err(|e| e.to_string())?.ip())
}

pub fn start_stream(target: IpAddr, secret: &str, client_ip: IpAddr, client_port: u16) -> Result<Vec<String>, String> {
    authenticated_command(target, secret, "START", &[client_ip.to_string(), client_port.to_string()])
}

pub fn stop_stream(target: IpAddr, secret: &str) -> Result<Vec<String>, String> {
    authenticated_command(target, secret, "STOP", &[])
}

pub fn ping(target: IpAddr, secret: &str) -> Result<Vec<String>, String> {
    authenticated_command(target, secret, "PING", &[])
}

//! pump-feed's Unix socket, read by the hot thread: a blocking read with a 1 ms timeout (no spinning: the thread
//! sleeps while the feed is quiet), lines split in place, reconnect on EOF or error.

use std::io::{ErrorKind, Read};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

pub const SOCKET: &str = "/root/pump-feed/data/feed.sock";
const WAIT: Duration = Duration::from_millis(1);

pub struct Feed {
    path: String,
    stream: Option<UnixStream>,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    retry_at: Instant,
    pub connected: bool,
    pub reconnects: u64,
}

impl Feed {
    pub fn new(path: &str) -> Feed {
        Feed { path: path.to_string(), stream: None, buf: vec![0; 8 << 20], start: 0, end: 0, retry_at: Instant::now(),
               connected: false, reconnects: 0 }
    }

    pub fn connect(&mut self) -> bool {
        match UnixStream::connect(&self.path).and_then(|s| s.set_read_timeout(Some(WAIT)).map(|_| s)) {
            Ok(s) => {
                self.stream = Some(s);
                self.connected = true;
                self.start = 0;
                self.end = 0;
                eprintln!("connected to pump-feed ({})", self.path);
                true
            }
            Err(e) => {
                self.connected = false;
                self.retry_at = Instant::now() + Duration::from_millis(200);
                if self.reconnects % 50 == 0 {
                    eprintln!("pump-feed {}: {e}; retrying", self.path);
                }
                self.reconnects += 1;
                false
            }
        }
    }

    fn drop_conn(&mut self, why: &str) {
        eprintln!("pump-feed: {why}; reconnecting");
        self.stream = None;
        self.connected = false;
        self.reconnects += 1;
        self.retry_at = Instant::now() + Duration::from_millis(200);
    }

    /// Every whole line that has arrived goes to `each`; waits at most ~1 ms when none has.
    pub fn poll(&mut self, mut each: impl FnMut(&[u8])) {
        if self.stream.is_none() {
            if Instant::now() < self.retry_at {
                std::thread::sleep(WAIT);
                return;
            }
            if !self.connect() {
                return;
            }
        }
        if self.end == self.buf.len() {
            if self.start > 0 {
                self.buf.copy_within(self.start..self.end, 0);
                self.end -= self.start;
                self.start = 0;
            } else {
                self.buf.resize(self.buf.len() * 2, 0);
            }
        }
        let stream = self.stream.as_mut().unwrap();
        match stream.read(&mut self.buf[self.end..]) {
            Ok(0) => {
                self.drop_conn("socket closed");
                return;
            }
            Ok(n) => self.end += n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => return,
            Err(e) => {
                self.drop_conn(&e.to_string());
                return;
            }
        }
        while let Some(nl) = memchr::memchr(b'\n', &self.buf[self.start..self.end]) {
            let line = self.start..self.start + nl;
            each(&self.buf[line]);
            self.start += nl + 1;
        }
        if self.start == self.end {
            self.start = 0;
            self.end = 0;
        }
    }
}

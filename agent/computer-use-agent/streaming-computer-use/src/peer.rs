use std::collections::VecDeque;
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use str0m::channel::ChannelId;
use str0m::format::Codec;
use str0m::media::{Direction, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, Rtc};

// Chosen, not measured: a 40 ms round trip and 20 Mbit/s
const ONE_WAY_DELAY: Duration = Duration::from_millis(20);
const BYTES_PER_SECOND: f64 = 20_000_000.0 / 8.0;
/// How often to look for something new to send
const POLL_INTERVAL: Duration = Duration::from_millis(1);
const PACKET_SIZE: usize = 2000;

pub enum Outgoing {
    Video(Vec<u8>),
    Text(String),
    Close,
}

pub enum Incoming {
    Open,
    Video(Vec<u8>),
    Text(String),
    KeyframeRequest,
}

struct DelayedPacket {
    leaves_at: Instant,
    contents: Vec<u8>,
    destination: SocketAddr,
}

/// One end of a WebRTC connection, which sends its packets over a simulated network.
pub struct Peer {
    rtc: Rtc,
    socket: UdpSocket,
    video: Option<Mid>,
    channel: Option<ChannelId>,
    delayed_packets: VecDeque<DelayedPacket>,
    link_is_free_at: Instant,
    started_at: Instant,
}

impl Peer {
    fn new() -> Result<Self> {
        let now = Instant::now();
        let mut rtc = Rtc::builder().clear_codecs().enable_h264(true).build(now);
        let socket = UdpSocket::bind("127.0.0.1:0")?;
        rtc.add_local_candidate(Candidate::host(socket.local_addr()?, "udp")?);
        Ok(Self {
            rtc,
            socket,
            video: None,
            channel: None,
            delayed_packets: VecDeque::new(),
            link_is_free_at: now,
            started_at: now,
        })
    }

    /// Return the computer side, which sends video, and the model side, which receives it.
    pub fn connect_pair() -> Result<(Self, Self)> {
        let mut computer = Self::new()?;
        let mut model = Self::new()?;
        let mut changes = computer.rtc.sdp_api();
        computer.video =
            Some(changes.add_media(MediaKind::Video, Direction::SendOnly, None, None, None));
        changes.add_channel("control".to_owned());
        let (offer, pending) = changes.apply().context("nothing to offer")?;
        let answer = model.rtc.sdp_api().accept_offer(offer)?;
        computer.rtc.sdp_api().accept_answer(pending, answer)?;
        Ok((computer, model))
    }

    /// Send and receive until told to close.
    pub fn run(
        mut self,
        outgoing: &Receiver<Outgoing>,
        mut on_incoming: impl FnMut(Incoming) -> Result<()>,
    ) -> Result<()> {
        let mut buffer = vec![0; PACKET_SIZE];
        loop {
            let timeout_at = self.drain(&mut on_incoming)?;
            self.send_due_packets()?;

            if let Ok(message) = outgoing.try_recv() {
                match message {
                    Outgoing::Video(data) => self.write_video(data)?,
                    Outgoing::Text(text) => self.write_text(&text)?,
                    Outgoing::Close => return Ok(()),
                }
                continue;
            }

            let now = Instant::now();
            if timeout_at <= now {
                self.rtc.handle_input(Input::Timeout(now))?;
                continue;
            }
            self.socket
                .set_read_timeout(Some((timeout_at - now).min(POLL_INTERVAL)))?;
            match self.socket.recv_from(&mut buffer) {
                Ok((size, source)) => {
                    let receive = Receive {
                        proto: Protocol::Udp,
                        source,
                        destination: self.socket.local_addr()?,
                        contents: buffer[..size].try_into()?,
                    };
                    self.rtc
                        .handle_input(Input::Receive(Instant::now(), receive))?;
                }
                Err(error)
                    if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// Handle everything the connection has ready, and return when it needs attention again.
    fn drain(&mut self, on_incoming: &mut impl FnMut(Incoming) -> Result<()>) -> Result<Instant> {
        loop {
            match self.rtc.poll_output()? {
                Output::Timeout(timeout_at) => return Ok(timeout_at),
                Output::Transmit(packet) => {
                    let send_time =
                        Duration::from_secs_f64(packet.contents.len() as f64 / BYTES_PER_SECOND);
                    self.link_is_free_at = self.link_is_free_at.max(Instant::now()) + send_time;
                    self.delayed_packets.push_back(DelayedPacket {
                        leaves_at: self.link_is_free_at + ONE_WAY_DELAY,
                        contents: packet.contents.to_vec(),
                        destination: packet.destination,
                    });
                }
                Output::Event(Event::ChannelOpen(channel, _)) => {
                    self.channel = Some(channel);
                    on_incoming(Incoming::Open)?;
                }
                Output::Event(Event::ChannelData(message)) => {
                    on_incoming(Incoming::Text(String::from_utf8(message.data.to_vec())?))?;
                }
                Output::Event(Event::MediaData(media)) => {
                    on_incoming(Incoming::Video(media.data.to_vec()))?;
                }
                Output::Event(Event::KeyframeRequest(_)) => {
                    on_incoming(Incoming::KeyframeRequest)?;
                }
                Output::Event(_) => {}
            }
        }
    }

    fn send_due_packets(&mut self) -> Result<()> {
        while let Some(packet) = self
            .delayed_packets
            .pop_front_if(|packet| packet.leaves_at <= Instant::now())
        {
            self.socket.send_to(&packet.contents, packet.destination)?;
        }
        Ok(())
    }

    fn write_video(&mut self, data: Vec<u8>) -> Result<()> {
        let video = self.video.context("this side does not send video")?;
        let writer = self.rtc.writer(video).context("the video is not ready")?;
        let payload_type = writer
            .payload_params()
            .find(|params| params.spec().codec == Codec::H264)
            .context("H.264 is not supported")?
            .pt();
        let now = Instant::now();
        let time = MediaTime::from_90khz((now - self.started_at).as_micros() as u64 * 9 / 100);
        writer.write(payload_type, now, time, data)?;
        Ok(())
    }

    fn write_text(&mut self, text: &str) -> Result<()> {
        let channel = self.channel.context("the data channel is not open")?;
        self.rtc
            .channel(channel)
            .context("the data channel is closed")?
            .write(false, text.as_bytes())?;
        Ok(())
    }
}

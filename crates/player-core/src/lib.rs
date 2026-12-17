use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

use web_time::Instant;

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(target_arch = "wasm32")]
use web_workers as thread;

use anyhow::{Context, Result, anyhow};
use crossbeam_channel::{Receiver, Sender, TrySendError, unbounded};
use miniter_audio::playback::{
    FrameClock, Gain, OutputDevice, OutputStream, SampleReceiver, SampleSender, StreamResampler,
    sample_queue,
};
use muxfin::demux::media::{self, VideoCodecKind, packet_pts_us, seek_to_sync_sample};
use rediakit_bitstream::sync::hevc_hvcc_has_rasl;

use symphonia::core::{
    codecs::{
        CodecParameters,
        audio::{AudioDecoder, AudioDecoderOptions},
        registry::CodecRegistry,
        video::well_known as video_codec_ids,
    },
    errors::Error as SymphoniaError,
    formats::{SeekMode, TrackType},
    meta::{MetadataRevision, StandardTag},
    packet::Packet as SymphoniaPacket,
    units::{Time, TimeBase},
};

fn get_codecs() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder::<symphonia_adapter_oporus::OpusDecoder>();
        registry
    })
}

const MIN_VIDEO_FRAMES_PREROLL: u64 = 8;
const PREROLL_MS: u32 = 500;

pub mod color;
pub mod playlist;
pub mod video;

pub use playlist::{expand_playlist, is_playlist_name, is_playlist_source};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackState {
    Idle,
    Loading,
    Buffering,
    Playing,
    Paused,
    Ended,
    Error,
}

/// A media source that the decoder can open.
/// Abstracts over native filesystem paths and in-memory byte buffers so
/// the same pipeline works on desktop, WASM (browser blobs / ropfs), and
/// Android (content:// URIs).
#[derive(Debug, Clone, PartialEq, Hash)]
pub enum MediaSource {
    Path(PathBuf),
    Bytes { name: String, bytes: Arc<[u8]> },
}

impl From<PathBuf> for MediaSource {
    fn from(p: PathBuf) -> Self {
        MediaSource::Path(p)
    }
}

impl From<&Path> for MediaSource {
    fn from(p: &Path) -> Self {
        MediaSource::Path(p.to_path_buf())
    }
}

impl MediaSource {
    /// A human-readable unique identifier for the source file
    /// (file name for paths, the `name` field for byte blobs).
    pub fn display_name(&self) -> String {
        match self {
            MediaSource::Path(p) => p.to_string_lossy().to_string(),
            MediaSource::Bytes { name, .. } => name.clone(),
        }
    }
}

/// Best-effort tag metadata for a media file.
#[derive(Debug, Clone, Default)]
pub struct TrackMeta {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub duration: Option<Duration>,
    /// Raw encoded image bytes (PNG/JPEG) from the first embedded visual.
    pub art: Option<Arc<Vec<u8>>>,
}

#[derive(Debug, Clone)]
pub struct PlayerSnapshot {
    pub state: PlaybackState,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub art: Option<Arc<Vec<u8>>>,
    pub source: Option<MediaSource>,
    pub position: Duration,
    pub duration: Option<Duration>,
    pub volume: f32,
    pub muted: bool,
    pub playback_rate: f32,
    pub has_video: bool,
    pub video_codec: Option<String>,
    pub video_hw: bool,
    pub video_width: u32,
    pub video_height: u32,
    pub video_fps: Option<f64>,
    pub video_frames_sent: u64,
    pub error: Option<String>,
    /// Exact reason hardware decoding was abandoned for this file, if a
    /// fallback happened. Surfaced to the user so a silent MediaCodec
    /// failure is diagnosable without a logcat session.
    pub video_fallback: Option<String>,
}

impl Default for PlayerSnapshot {
    fn default() -> Self {
        Self {
            state: PlaybackState::Idle,
            title: None,
            artist: None,
            album: None,
            art: None,
            source: None,
            position: Duration::ZERO,
            duration: None,
            volume: 1.0,
            muted: false,
            playback_rate: 1.0,
            has_video: false,
            video_codec: None,
            video_hw: false,
            video_width: 0,
            video_height: 0,
            video_fps: None,
            video_frames_sent: 0,
            error: None,
            video_fallback: None,
        }
    }
}

#[derive(Debug)]
enum Command {
    Load(MediaSource),
    Play,
    Pause,
    Toggle,
    Seek(Duration, u64),
    SetVolume(f32),
    SetMuted(bool),
    ToggleMute,
    SetVideoPrefs(video::VideoDecoderPrefs),
    Shutdown,
}

#[derive(Clone)]
pub struct AudioPlayer {
    inner: Arc<AudioPlayerInner>,
    video_rx: crossbeam_channel::Receiver<video::DecodedVideoFrame>,
}

struct AudioPlayerInner {
    tx: Sender<Command>,
    shared: Arc<Shared>,
    #[allow(dead_code)]
    video_tx: crossbeam_channel::Sender<video::DecodedVideoFrame>,
}

impl Drop for AudioPlayerInner {
    fn drop(&mut self) {
        self.tx.send(Command::Shutdown).ok();
    }
}

impl AudioPlayer {
    pub fn video_rx(&self) -> crossbeam_channel::Receiver<video::DecodedVideoFrame> {
        self.video_rx.clone()
    }

    pub fn seek_serial(&self) -> u64 {
        self.inner.shared.seek_serial.load(Ordering::Acquire)
    }

    pub fn load_serial(&self) -> u64 {
        self.inner.shared.load_serial.load(Ordering::Acquire)
    }

    /// Deprecated: use `load_serial()` instead.
    pub fn generation(&self) -> u64 {
        self.load_serial()
    }
}

struct Shared {
    status: Mutex<PlayerSnapshot>,
    is_playing: Arc<AtomicBool>,
    output_healthy: OnceLock<Arc<AtomicBool>>,
    /// Frames played at the OUTPUT sample rate since the last position base.
    played_frames: FrameClock,
    /// Media-time position base in output frames (set on seek), added to
    /// `played_frames * playback_rate` to derive the current position.
    base_media_frames: AtomicU64,
    output_sample_rate: AtomicU32,
    /// Current output gain applied in the CPAL callback. Zeroed while muted.
    gain: Gain,
    /// Logical volume to restore on unmute (never zeroed by mute).
    unmute_volume_bits: AtomicU32,
    muted: AtomicBool,
    /// Playback rate in (0.25 ..= 4.0), 1.0 = normal.
    playback_rate_bits: AtomicU32,
    /// Incremented on every `decode_file_to_queue` call to signal a new
    /// file load. VideoSink uses this to distinguish new-file from seek.
    load_serial: AtomicU64,
    /// Monotonically increasing serial for seek ordering.  Bumped before
    /// every `Command::Seek` is sent.  `perform_seek` checks this to avoid
    /// overwriting a newer seek's optimistic clock rebase.
    seek_serial: AtomicU64,
    /// Whether playback should resume after buffering completes.
    /// Can be changed by Play/Pause during Buffering state.
    resume_intent: AtomicBool,

    /// Whether a video track was found in the current file.
    has_video: AtomicBool,
    /// Incremented on every video frame successfully sent to the video channel.
    /// The audio thread can check this without waiting for the UI thread.
    video_frames_sent: AtomicU64,
    /// Hardware-decode preference bits: bit0 = try_hw, bit1 = allow_sw.
    /// Written by `SetVideoPrefs`, read when a file's decoder is created.
    video_pref_bits: AtomicU32,
}

// CPAL streams are not `Send`/`Sync`, so need thread-local storage for wasm.
#[cfg(target_arch = "wasm32")]
thread_local! {
    static AUDIO_STREAM: std::cell::OnceCell<OutputStream> = const { std::cell::OnceCell::new() };
}

impl AudioPlayer {
    pub fn spawn() -> Result<Self> {
        Self::spawn_with_prefs(video::VideoDecoderPrefs::default())
    }

    pub fn spawn_with_prefs(prefs: video::VideoDecoderPrefs) -> Result<Self> {
        let shared = Arc::new(Shared {
            status: Mutex::new(PlayerSnapshot::default()),
            is_playing: Arc::new(AtomicBool::new(false)),
            output_healthy: OnceLock::new(),
            played_frames: FrameClock::new(),
            base_media_frames: AtomicU64::new(0),
            output_sample_rate: AtomicU32::new(48_000),
            gain: Gain::default(),
            unmute_volume_bits: AtomicU32::new(1.0f32.to_bits()),
            muted: AtomicBool::new(false),
            playback_rate_bits: AtomicU32::new(1.0f32.to_bits()),
            load_serial: AtomicU64::new(0),
            seek_serial: AtomicU64::new(0),
            resume_intent: AtomicBool::new(true),

            has_video: AtomicBool::new(false),
            video_frames_sent: AtomicU64::new(0),
            video_pref_bits: AtomicU32::new(prefs.bits()),
        });

        let (tx, rx) = unbounded();
        let (video_tx, video_rx) = crossbeam_channel::bounded(256);
        let thread_shared = shared.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let (stream, queue) = AudioQueue::open(&shared)?;
            stream.play()?;

            let thread_video_tx = video_tx.clone();

            std::thread::Builder::new()
                .name("repadio-audio".into())
                .spawn({
                    let err_shared = thread_shared.clone();

                    move || {
                        let stream = stream;

                        let result =
                            run_command_loop(&rx, &queue, &thread_shared, &thread_video_tx);

                        drop(stream);

                        if let Err(err) = result {
                            set_error(err_shared.as_ref(), &err);
                            log::error!("audio thread: {err}");
                        }
                    }
                })
                .context("failed to spawn audio thread")?;
        }

        #[cfg(target_arch = "wasm32")]
        audio_thread_wasm(rx, thread_shared, &video_tx).context("failed to start WASM audio")?;

        Ok(Self {
            inner: Arc::new(AudioPlayerInner {
                tx,
                shared,
                video_tx,
            }),
            video_rx,
        })
    }

    /// MUST be called from a user-gesture handler on WASM (click/touch)
    /// to satisfy browser autoplay policy. Safe to call repeatedly. No-op on desktop.
    pub fn resume_audio() {
        #[cfg(target_arch = "wasm32")]
        AUDIO_STREAM.with(|cell| {
            if let Some(stream) = cell.get() {
                if let Err(e) = stream.play() {
                    web_sys::console::log_1(
                        &format!("resume_audio: stream.play() failed: {e:?}").into(),
                    );
                }
            } else {
                web_sys::console::log_1(&"resume_audio: stream not ready yet".into());
            }
        });
    }

    fn send(&self, cmd: Command) -> Result<()> {
        self.inner
            .tx
            .send(cmd)
            .map_err(|_| anyhow!("audio thread is not running"))
    }

    pub fn load(&self, path: impl Into<MediaSource>) -> Result<()> {
        // User-driven load (file pick / playlist tap) is a gesture; unlock WebAudio.
        Self::resume_audio();
        self.send(Command::Load(path.into()))
    }
    pub fn play(&self) -> Result<()> {
        Self::resume_audio();
        self.send(Command::Play)
    }
    pub fn pause(&self) -> Result<()> {
        self.send(Command::Pause)
    }
    pub fn toggle(&self) -> Result<()> {
        Self::resume_audio();
        self.send(Command::Toggle)
    }
    pub fn seek(&self, position: Duration) -> Result<()> {
        // Optimistically update the position clock so the UI doesn't flicker
        // back to the old position while the audio thread processes the seek.
        let shared = &self.inner.shared;
        let rate = shared.output_sample_rate.load(Ordering::Acquire).max(1);
        let base = (position.as_secs_f64() * rate as f64) as u64;
        shared.base_media_frames.store(base, Ordering::Release);
        shared.played_frames.reset();
        let serial = shared.seek_serial.fetch_add(1, Ordering::AcqRel) + 1;
        self.send(Command::Seek(position, serial))
    }
    pub fn set_volume(&self, volume: f32) -> Result<()> {
        let v = volume.clamp(0.0, 2.0);
        let shared = &self.inner.shared;
        // Keep the logical volume independent of mute so unmute restores it.
        shared
            .unmute_volume_bits
            .store(v.to_bits(), Ordering::Release);
        if !shared.muted.load(Ordering::Acquire) {
            shared.gain.set(v);
        }
        {
            let mut s = lock_status(shared);
            s.volume = v;
        }
        self.send(Command::SetVolume(v))
    }
    pub fn set_muted(&self, muted: bool) -> Result<()> {
        self.send(Command::SetMuted(muted))
    }
    pub fn toggle_mute(&self) -> Result<()> {
        self.send(Command::ToggleMute)
    }
    /// Playback rate in `0.25 ..= 4.0`; `1.0` is normal speed.
    pub fn set_speed(&self, speed: f32) -> Result<()> {
        if !speed.is_finite() {
            anyhow::bail!("invalid playback rate");
        }
        let s = speed.clamp(0.25, 4.0);
        // Fold wall progress into the media base so the clock doesn't jump.
        let shared = &self.inner.shared;
        let old = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
        if s == old {
            return Ok(());
        }
        let played = shared.played_frames.take();
        let add = (played as f64 * old as f64).round() as u64;
        shared.base_media_frames.fetch_add(add, Ordering::AcqRel);
        shared
            .playback_rate_bits
            .store(s.to_bits(), Ordering::Release);
        let state = {
            let mut st = lock_status(shared);
            st.playback_rate = s;
            st.state
        };
        if matches!(
            state,
            PlaybackState::Playing
                | PlaybackState::Paused
                | PlaybackState::Buffering
                | PlaybackState::Loading
        ) {
            self.seek(self.position())?;
        }
        Ok(())
    }
    pub fn playback_rate(&self) -> f32 {
        f32::from_bits(self.inner.shared.playback_rate_bits.load(Ordering::Acquire))
    }
    pub fn has_video(&self) -> bool {
        self.inner.shared.has_video.load(Ordering::Acquire)
    }
    /// Hardware-decode preferences. Takes effect on the next file load
    /// (decoder creation), not mid-stream.
    pub fn set_video_prefs(&self, prefs: video::VideoDecoderPrefs) -> Result<()> {
        self.inner
            .shared
            .video_pref_bits
            .store(prefs.bits(), Ordering::Release);
        self.send(Command::SetVideoPrefs(prefs))
    }
    pub fn video_prefs(&self) -> video::VideoDecoderPrefs {
        video::VideoDecoderPrefs::from_bits(
            self.inner.shared.video_pref_bits.load(Ordering::Acquire),
        )
    }

    /// Current playback position derived from output frames.
    /// For video-only files this advances via injected silence samples.
    /// Advances at `wall_seconds * playback_rate`.
    pub fn position(&self) -> Duration {
        let shared = &self.inner.shared;
        let rate = shared.output_sample_rate.load(Ordering::Acquire).max(1) as f64;
        let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire)) as f64;
        let frames = shared.base_media_frames.load(Ordering::Acquire) as f64
            + shared.played_frames.consumed() as f64 * speed;
        Duration::from_secs_f64(frames / rate)
    }

    pub fn is_playing(&self) -> bool {
        self.inner.shared.is_playing.load(Ordering::Acquire)
    }

    pub fn snapshot(&self) -> PlayerSnapshot {
        let shared = &self.inner.shared;

        let mut snap = lock_status(shared).clone();
        snap.position = self.position();
        snap.volume = f32::from_bits(shared.unmute_volume_bits.load(Ordering::Acquire));
        snap.muted = shared.muted.load(Ordering::Acquire);
        snap.playback_rate = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
        snap.has_video = shared.has_video.load(Ordering::Acquire);
        snap.video_frames_sent = shared.video_frames_sent.load(Ordering::Acquire);
        snap
    }
}

fn open_media(src: MediaSource) -> Result<Box<dyn symphonia::core::formats::FormatReader>> {
    let (stream, ext) = match src {
        MediaSource::Path(path) => {
            if path.metadata().is_ok_and(|m| m.len() == 0) {
                anyhow::bail!("empty file {} (0 bytes on disk)", path.display());
            }
            media::open_mss_from_path(&path)
                .with_context(|| format!("failed to open {}", path.display()))?
        }
        MediaSource::Bytes { name, bytes } => {
            if bytes.is_empty() {
                anyhow::bail!(
                    "empty file bytes for {name} (0 bytes): the file picker returned no data, re-pick the file"
                );
            }
            media::open_mss_from_bytes(bytes, Path::new(&name).extension().and_then(|e| e.to_str()))
        }
    };
    media::probe(stream, ext.as_deref()).context("unsupported or unreadable media container")
}

pub fn probe_track_meta(path: &Path) -> TrackMeta {
    probe_media_source(MediaSource::Path(path.to_path_buf()))
}

pub fn probe_media_source(source: MediaSource) -> TrackMeta {
    let mut meta = TrackMeta::default();

    let mut reader = match open_media(source.clone()) {
        Ok(reader) => reader,
        Err(e) => {
            log::warn!("probe_media_source({}): {e:#}", source.display_name());
            return meta;
        }
    };

    if let Some(rev) = reader.metadata().current() {
        apply_revision(&mut meta, rev);
    }

    if let Some(track) = media::track(&*reader, TrackType::Audio)
        && let Some(CodecParameters::Audio(params)) = &track.codec_params
        && let (Some(frames), Some(rate)) = (track.num_frames, params.sample_rate)
        && rate > 0
    {
        meta.duration = Some(Duration::from_secs_f64(frames as f64 / rate as f64));
    } else if let Some(track) = media::track(&*reader, TrackType::Video) {
        meta.duration = track_duration_secs(track);
    }

    meta
}

fn apply_revision(meta: &mut TrackMeta, rev: &MetadataRevision) {
    for tag in &rev.media.tags {
        match &tag.std {
            Some(StandardTag::TrackTitle(title)) if meta.title.is_none() => {
                meta.title = Some(title.to_string());
            }
            Some(StandardTag::Artist(artist)) if meta.artist.is_none() => {
                meta.artist = Some(artist.to_string());
            }
            Some(StandardTag::Album(album)) if meta.album.is_none() => {
                meta.album = Some(album.to_string());
            }
            _ => {}
        }
    }
    if meta.art.is_none()
        && let Some(visual) = rev.media.visuals.first()
    {
        meta.art = Some(Arc::new(visual.data.to_vec()));
    }
}

fn track_duration_secs(track: &symphonia::core::formats::Track) -> Option<Duration> {
    let tb = track.time_base?;
    if let Some(d) = track.duration {
        let secs = d.get() as f64 * tb.numer.get() as f64 / tb.denom.get() as f64;
        if secs > 0.0 {
            return Some(Duration::from_secs_f64(secs));
        }
    }
    if let Some(nf) = track.num_frames {
        let secs = nf as f64 * tb.numer.get() as f64 / tb.denom.get() as f64;
        if secs > 0.0 {
            return Some(Duration::from_secs_f64(secs));
        }
    }
    None
}

fn track_fps(track: &symphonia::core::formats::Track) -> Option<f64> {
    let tb = track.time_base?;
    let tick_secs = tb.numer.get() as f64 / tb.denom.get() as f64;
    if tick_secs <= 0.0 {
        return None;
    }
    let fps = match (track.duration, track.num_frames) {
        (Some(d), Some(nf)) if d.get() > 0 && nf > 0 => nf as f64 / (d.get() as f64 * tick_secs),
        _ => return None,
    };
    (fps.is_finite() && fps > 0.0).then_some(fps)
}

/// WASM entry point: sets up CPAL synchronously, stores the stream in a
/// static `OnceLock`, and spawns the decode/command loop onto a real
/// Web Worker via `web_workers` so that blocking I/O and channel waits

#[cfg(target_arch = "wasm32")]
fn audio_thread_wasm(
    cmd_rx: Receiver<Command>,
    shared: Arc<Shared>,
    video_tx: &crossbeam_channel::Sender<video::DecodedVideoFrame>,
) -> Result<()> {
    let isolated = js_sys::Reflect::get(
        &js_sys::global(),
        &wasm_bindgen::JsValue::from_str("crossOriginIsolated"),
    )
    .map(|value| value.as_bool().unwrap_or(false))
    .unwrap_or(false);
    if !isolated {
        if let Some(window) = web_sys::window() {
            let storage = window.session_storage().ok().flatten();
            let seen = storage
                .as_ref()
                .and_then(|storage| storage.get_item("repadio-coi-reload").ok())
                .flatten()
                .is_some();
            if !seen {
                if let Some(storage) = &storage {
                    let _ = storage.set_item("repadio-coi-reload", "1");
                }
                let _ = window.location().reload();
            }
        }
        return Err(anyhow!(
            "cross-origin isolation unavailable; COI service worker reload required for the audio worker"
        ));
    }

    let (stream, queue) = AudioQueue::open(&shared)?;
    AUDIO_STREAM.with(|cell| {
        cell.set(stream)
            .map_err(|_| anyhow!("audio stream already initialized"))
    })?;

    // Real thread (Web Worker) via web_workers. blocking I/O, channel
    // sends, and thread::sleep all work correctly here.
    let thread_video_tx = video_tx.clone();
    web_workers::spawn(move || {
        let result = run_command_loop(&cmd_rx, &queue, &shared, &thread_video_tx);
        if let Err(err) = result {
            set_error(shared.as_ref(), &err);
            web_sys::console::log_1(&format!("audio thread error: {err}").into());
        }
    });

    Ok(())
}

struct AudioQueue {
    tx: SampleSender,
    rx: SampleReceiver,
    channels: usize,
    rate: u32,
}

impl AudioQueue {
    fn open(shared: &Shared) -> Result<(OutputStream, Self)> {
        let device = OutputDevice::select(None, None)?;
        let format = device.format();
        let (tx, rx) = sample_queue(format.samples_for_seconds(4.0));
        let stream = device.open_queue(
            rx.clone(),
            shared.gain.clone(),
            shared.played_frames.clone(),
            shared.is_playing.clone(),
        )?;
        shared
            .output_sample_rate
            .store(format.sample_rate, Ordering::Release);
        let _ = shared.output_healthy.set(stream.health());
        Ok((
            stream,
            Self {
                tx,
                rx,
                rate: format.sample_rate,
                channels: format.channels as usize,
            },
        ))
    }

    fn enqueue(
        &self,
        mut samples: &[f32],
        commands: &Receiver<Command>,
        shared: &Arc<Shared>,
        phase: &mut Option<SeekPhase>,
    ) -> Option<CommandAction> {
        while !samples.is_empty() {
            let frames = self.tx.push_frames(samples, self.channels);
            samples = &samples[frames * self.channels..];
            if !samples.is_empty() {
                resume_after_preroll_timeout(phase, shared);
                match drain_commands(commands, shared) {
                    CommandAction::Continue => thread::sleep(Duration::from_millis(2)),
                    action => return Some(action),
                }
            }
        }
        None
    }
}

fn lock_status(shared: &Shared) -> std::sync::MutexGuard<'_, PlayerSnapshot> {
    shared.status.lock().unwrap_or_else(|e| e.into_inner())
}

fn set_error(shared: &Shared, err: &(impl std::fmt::Display + ?Sized)) {
    shared.is_playing.store(false, Ordering::Release);
    let mut s = lock_status(shared);
    s.state = PlaybackState::Error;
    s.error = Some(err.to_string());
}

#[allow(clippy::too_many_arguments)]
fn run_command_loop(
    cmd_rx: &Receiver<Command>,
    queue: &AudioQueue,
    shared: &Arc<Shared>,
    video_tx: &crossbeam_channel::Sender<video::DecodedVideoFrame>,
) -> Result<()> {
    loop {
        match cmd_rx.recv() {
            Ok(Command::Load(path)) => {
                match &path {
                    MediaSource::Path(p) => {
                        log::info!("audio thread processing load: {} (path)", p.display())
                    }
                    MediaSource::Bytes { name, bytes } => log::info!(
                        "audio thread processing load: {name} ({} bytes)",
                        bytes.len()
                    ),
                }
                let mut next = Some(path);
                let mut pending_seek: Option<(Duration, u64)> = None;
                'decode: while let Some(path) = next.take() {
                    match decode_file_to_queue(
                        path,
                        cmd_rx,
                        queue,
                        shared.clone(),
                        video_tx,
                        pending_seek.take(),
                    ) {
                        Ok(DecodeOutcome::Idle) => next = None,
                        Ok(DecodeOutcome::Seek(target, serial)) => {
                            pending_seek = Some((target, serial));
                            next = lock_status(shared).source.clone();
                        }
                        Ok(DecodeOutcome::Load(path)) => next = Some(path),
                        Ok(DecodeOutcome::Shutdown) => return Ok(()),
                        Err(err) => {
                            log::error!("decode error: {err:#}");
                            set_error(shared.as_ref(), &format!("{err:#}"));
                            break 'decode;
                        }
                    }
                }
            }
            Ok(cmd) => match apply_command(cmd, shared) {
                CommandAction::Continue => {}
                CommandAction::Seek(..) => {}
                CommandAction::Load(path) => {
                    if let Err(err) =
                        decode_file_to_queue(path, cmd_rx, queue, shared.clone(), video_tx, None)
                    {
                        log::error!("decode error: {err:#}");
                        set_error(shared.as_ref(), &format!("{err:#}"));
                    }
                }
                CommandAction::Shutdown => return Ok(()),
            },
            Err(_) => return Ok(()),
        }
    }
}

enum DecodeOutcome {
    Idle,
    Seek(Duration, u64),
    Load(MediaSource),
    Shutdown,
}

struct VideoDecodeState {
    track_id: u32,
    decoder: video::VideoDecoder,
    time_base: TimeBase,
    codec: VideoCodecKind,
    need_keyframe: bool,
    keyframe_wait: u32,
    /// Consecutive packets with zero drained frames (HW stall watchdog).
    stall_packets: u32,
    /// When the current streak of empty HW drains started, for the reason
    /// reported to the user.
    stall_since: Option<Instant>,
    /// PTS (µs) of the packet that restarted this decoder after a
    /// keyframe-gated resume (fallback, reset or seek).
    resync_pts: Option<i64>,
    /// Set on that same resume and cleared once a non-RASL packet arrives:
    /// the CRA/BLA's skipped-leading pictures must not reach the fresh
    /// decoder (see `handle_video_packet`).
    drop_leading: bool,
    /// Set once the hardware backend hands back a frame. A decoder that has
    /// already proven it works gets a longer leash before the stall watchdog
    /// gives up on it.
    hw_ever_output: bool,
    /// Set when the decoder is swapped for another implementation
    /// mid-stream. Holds the PTS of the last sync sample the outgoing
    /// decoder was fed: the replacement cannot resume from the middle of a
    /// GOP, and waiting forward for the next keyframe stalls until the track
    /// ends on long-GOP material. The loop rewinds the demuxer here instead.
    rewind_to: Option<Duration>,
    /// PTS (µs) of the most recent sync sample handed to the decoder,
    /// including the first one at load. Independent of `resync_pts`, which
    /// only tracks keyframe-gated resumes and so is unset when a track simply
    /// starts on a keyframe.
    last_sync_pts: Option<i64>,
}

/// State for the two-phase accurate seek / buffering.
/// Decoded output before `target` is discarded; playback starts once the
/// audio stream reaches `target` AND at least `min_samples` are queued
/// AND video has produced a few presentable frames (or a timeout fires).
struct SeekPhase {
    target: Duration,
    min_samples: usize,
    audio_reached: bool,
    started: Instant,
}

impl SeekPhase {
    fn new(target: Duration, out_rate: u32, out_channels: usize) -> Self {
        Self {
            target,
            min_samples: (out_rate as usize * out_channels * PREROLL_MS as usize) / 1000,
            audio_reached: target.is_zero(),
            started: Instant::now(),
        }
    }
}

fn video_preroll_ok(shared: &Shared) -> bool {
    if !shared.has_video.load(Ordering::Acquire) {
        return true;
    }
    shared.video_frames_sent.load(Ordering::Acquire) >= MIN_VIDEO_FRAMES_PREROLL
}

/// Start playback when preroll has waited longer than it should.
///
/// Preroll normally ends at the gate that runs after each pushed sample, but
/// both sample-pushing loops can block on a *full* queue — which is exactly
/// what happens while preroll is still waiting for a video frame (nothing
/// drains while paused). In that state the gate is unreachable, so the
/// timeout must also be honoured from inside the blocking loops. Without it
/// playback hangs in `Buffering` forever and the demuxer never reaches the
/// video keyframe that preroll is waiting on.
fn resume_after_preroll_timeout(seek_phase: &mut Option<SeekPhase>, shared: &Shared) {
    if !seek_phase
        .as_ref()
        .is_some_and(|ph| ph.started.elapsed() > Duration::from_secs(5))
    {
        return;
    }
    finish_preroll(seek_phase, shared);
}

fn finish_preroll(seek_phase: &mut Option<SeekPhase>, shared: &Shared) {
    let resume = shared.resume_intent.load(Ordering::Acquire);
    shared.is_playing.store(resume, Ordering::Release);
    let mut status = lock_status(shared);
    status.state = if resume {
        PlaybackState::Playing
    } else {
        PlaybackState::Paused
    };
    *seek_phase = None;
}

/// Publish the decoder's hardware-failure reason into the snapshot so the UI
/// can show it instead of the failure only existing in logcat.
fn note_hw_fallback(state: &VideoDecodeState, shared: &Shared) {
    let Some(reason) = state.decoder.fallback_reason() else {
        return;
    };
    let mut status = lock_status(shared);
    if status.video_fallback.as_deref() != Some(reason) {
        status.video_fallback = Some(reason.to_string());
    }
}

/// Empty-drain window the hardware stall watchdog tolerates, in ms, before it
/// declares the decoder dead.
///
/// A decoder that has already emitted a picture gets the shorter window: from
/// then on silence really is a death sentence, and a single slow GOP boundary
/// should not condemn a backend that is demonstrably alive.
///
/// A decoder that has emitted *nothing* yet gets the longer one. Until the
/// first picture exists there is no evidence either way, and the first picture
/// cannot appear before the leading keyframe has been decoded in full — tens of
/// milliseconds of accelerator work on top of the per-packet framing the decode
/// thread does on the same core. Judging a backend on a tenth of a second here
/// demotes healthy hardware on every file whose first packet is a large IDR.
const HW_STALL_MIN_MS_COLD: u128 = 2_000;
const HW_STALL_MIN_MS_PROVEN: u128 = 1_000;
const KEYFRAME_WAIT_PACKETS: u32 = 1_000;

fn mark_rewind(state: &mut VideoDecodeState) {
    state.rewind_to = state
        .last_sync_pts
        .filter(|us| *us >= 0)
        .map(|us| Duration::from_micros(us as u64));
}

fn handle_video_packet(
    state: &mut VideoDecodeState,
    packet: &SymphoniaPacket,
    video_tx: &crossbeam_channel::Sender<video::DecodedVideoFrame>,
    load_serial: u64,
    min_pts: Option<Duration>,
    shared: &Shared,
) {
    let is_sync = state.codec.packet_is_sync(&packet.data);

    if state.need_keyframe {
        if !is_sync {
            state.keyframe_wait = state.keyframe_wait.saturating_add(1);
            if state.keyframe_wait < KEYFRAME_WAIT_PACKETS {
                return;
            }
            log::warn!(
                "no keyframe after {} packets; feeding anyway",
                state.keyframe_wait
            );
        }
        state.need_keyframe = false;
        state.keyframe_wait = 0;
        state.resync_pts = Some(packet_pts_us(packet, &state.time_base));
        state.drop_leading = true;
    }

    let pts_us = packet_pts_us(packet, &state.time_base);
    if is_sync {
        state.last_sync_pts = Some(pts_us);
    }
    let fallback = Duration::from_micros(pts_us.max(0) as u64);

    if let Some(resync) = state.resync_pts {
        if pts_us < resync {
            log::trace!("[hvp] drop leading picture pts={pts_us} (< resync {resync})");
            return;
        }
    }

    // Drop the CRA/BLA's trailing RASL pictures (NAL types 8/9). In an
    // open-GOP HEVC stream they follow the IRAP in decode order but predict
    // from the *previous* GOP, which a decoder that just resumed mid-stream
    // never saw. Feeding them makes it reject the GOP boundary, reset, and
    // then wait for the next keyframe that never comes — which is why
    // open-GOP HEVC stayed black after a hardware fallback while closed-GOP
    // (IDR) files and H.264 played fine. PTS-based dropping cannot catch
    // them: the demux reports a DTS-derived PTS, so they score *higher* than
    // the keyframe above. The flag clears on the first non-RASL packet.
    if state.drop_leading && !is_sync {
        if let VideoCodecKind::Hevc { nal_len_size } = state.codec {
            if hevc_hvcc_has_rasl(&packet.data, nal_len_size) {
                log::trace!("[hvp] drop RASL leading picture pts_us={pts_us}");
                return;
            }
        }
        state.drop_leading = false;
    }

    let was_hw = state.decoder.is_hardware();
    log::trace!(
        "[hvp] packet track={} pts={:?} pts_us={} is_sync={} len={} was_hw={} need_kf={}",
        packet.track_id,
        packet.pts,
        pts_us,
        is_sync,
        packet.data.len(),
        was_hw,
        state.need_keyframe
    );
    if let Err(e) = state
        .decoder
        .send_packet(&packet.data, pts_us, is_sync, load_serial)
    {
        log::warn!("video decode error: {e}, resetting decoder");
        note_hw_fallback(state, shared);
        state.decoder.reset();
        state.need_keyframe = true;
        return;
    }
    if was_hw && !state.decoder.is_hardware() {
        log::warn!("HW->SW fallback mid-stream, waiting for next keyframe");
        lock_status(shared).video_hw = false;
        note_hw_fallback(state, shared);
        mark_rewind(state);
        if !is_sync {
            state.need_keyframe = true;
            return;
        }
        state.need_keyframe = false;
        state.keyframe_wait = 0;
        state.resync_pts = Some(pts_us);
        state.drop_leading = true;
        let frames = state.decoder.drain_frames(fallback, load_serial);
        for frame in frames.into_iter() {
            if let Some(min) = min_pts {
                if frame.pts + Duration::from_millis(500) < min {
                    continue;
                }
            }
            shared.video_frames_sent.fetch_add(1, Ordering::Release);
            if video_tx.try_send(frame).is_err() {
                log::trace!("[hvp] video_tx full, dropping frame (non-blocking)");
            }
        }
        return;
    }
    let drain_was_hw = state.decoder.is_hardware();
    let frames = state.decoder.drain_frames(fallback, load_serial);
    // HW stall watchdog: MediaCodec failures are silent (zero output, zero
    // error), so a HW decoder that accepts packets but emits nothing would
    // spin forever on a black screen. Once a streak of empty drains spans
    // the watchdog window, force SW fallback the same way a decode error
    // does. The time floor matters because the demux can feed those 10
    // packets in a couple of milliseconds — long before the codec thread
    // has produced its first frame — which would otherwise demote every
    // file to software decoding.
    if drain_was_hw && frames.is_empty() {
        if state.stall_packets == 0 {
            state.stall_since = Some(Instant::now());
        }
        state.stall_packets = state.stall_packets.saturating_add(1);
    } else {
        if drain_was_hw {
            state.hw_ever_output = true;
        }
        state.stall_packets = 0;
        state.stall_since = None;
    }
    let stall_elapsed_ms = state
        .stall_since
        .map(|t| t.elapsed().as_millis())
        .unwrap_or(0);
    let stall_floor_ms = state
        .decoder
        .stall_watchdog_floor(state.hw_ever_output)
        .as_millis();
    if state.stall_packets >= 10
        && stall_elapsed_ms >= stall_floor_ms
        && state.decoder.is_hardware()
    {
        let elapsed_ms = stall_elapsed_ms;
        let reason = format!(
            "hardware decoder accepted 10 packets ({elapsed_ms} ms) with zero output and reported no error"
        );
        log::warn!("{reason}; falling back to SW");
        let fell_back = state.decoder.fallback_to_software(&reason);
        if !fell_back {
            log::warn!("HW stall: no SW fallback available; resetting HW decoder");
            state.decoder.reset();
        } else {
            lock_status(shared).video_hw = false;
            note_hw_fallback(state, shared);
            mark_rewind(state);
        }
        // When fallback created a fresh SW decoder, feed the current packet
        // to it if it is a keyframe (it references no prior HW state), then
        // drain. Otherwise the SW decoder sits empty until the *next*
        // keyframe while preroll keeps waiting.
        let fed = fell_back
            && !state.decoder.is_hardware()
            && is_sync
            && state
                .decoder
                .send_packet(&packet.data, pts_us, true, load_serial)
                .is_ok();
        if fed {
            for frame in state.decoder.drain_frames(fallback, load_serial) {
                if let Some(min) = min_pts {
                    if frame.pts + Duration::from_millis(500) < min {
                        continue;
                    }
                }
                shared.video_frames_sent.fetch_add(1, Ordering::Release);
                if video_tx.try_send(frame).is_err() {
                    log::trace!("[hvp] video_tx full, dropping frame (non-blocking)");
                }
            }
            state.need_keyframe = false;
            state.keyframe_wait = 0;
            state.resync_pts = Some(pts_us);
            state.drop_leading = true;
        } else {
            state.need_keyframe = true;
        }
        state.stall_packets = 0;
        state.stall_since = None;
        return;
    }
    if drain_was_hw && !state.decoder.is_hardware() {
        log::warn!("HW->SW fallback during drain, waiting for next keyframe");
        lock_status(shared).video_hw = false;
        note_hw_fallback(state, shared);
        mark_rewind(state);
        state.need_keyframe = true;
    }
    for (i, frame) in frames.into_iter().enumerate() {
        if let Some(min) = min_pts {
            if frame.pts + Duration::from_millis(500) < min {
                log::trace!("[hvp] skip frame {} pts={:?} (min={:?})", i, frame.pts, min);
                continue;
            }
        }
        log::trace!(
            "[hvp] sending frame {} pts={:?} load_serial={}",
            i,
            frame.pts,
            load_serial
        );
        shared.video_frames_sent.fetch_add(1, Ordering::Release);
        if video_tx.try_send(frame).is_err() {
            log::trace!("[hvp] video_tx full, dropping frame (non-blocking)");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_file_to_queue(
    source: MediaSource,
    cmd_rx: &Receiver<Command>,
    queue: &AudioQueue,
    shared: Arc<Shared>,
    video_tx: &crossbeam_channel::Sender<video::DecodedVideoFrame>,
    initial_seek: Option<(Duration, u64)>,
) -> Result<DecodeOutcome> {
    let out_channels = queue.channels;
    let out_rate = queue.rate;
    let flush_rx = &queue.rx;
    reset_audio_queue_and_clock(&shared, flush_rx);
    shared.load_serial.fetch_add(1, Ordering::Release);
    shared.video_frames_sent.store(0, Ordering::Release);

    let display_name = match &source {
        MediaSource::Path(p) => p.file_name().map(|v| v.to_string_lossy().to_string()),
        MediaSource::Bytes { name, .. } => Some(name.clone()),
    };

    {
        let mut s = lock_status(&shared);
        s.state = PlaybackState::Loading;
        s.source = Some(source.clone());
        s.title = display_name;
        s.artist = None;
        s.album = None;
        s.art = None;
        s.position = Duration::ZERO;
        s.duration = None;
        s.error = None;
    }

    if initial_seek.is_none() {
        shared.resume_intent.store(true, Ordering::Release);
    }

    let mut format = open_media(source)?;
    {
        let mut meta = TrackMeta::default();
        if let Some(rev) = format.metadata().current() {
            apply_revision(&mut meta, rev);
        }

        let mut s = lock_status(&shared);
        if let Some(t) = meta.title {
            s.title = Some(t);
        }
        s.artist = meta.artist;
        s.album = meta.album;
        s.art = meta.art;
    }

    // Audio track is optional. video-only files are valid.
    let audio_track = media::track(&*format, TrackType::Audio);

    let mut video_state: Option<VideoDecodeState> = None;
    let mut video_duration: Option<Duration> = None;
    'video_init: {
        let prefs =
            video::VideoDecoderPrefs::from_bits(shared.video_pref_bits.load(Ordering::Acquire));
        let vtrack = media::track(&*format, TrackType::Video);
        let Some(vtrack) = vtrack else {
            break 'video_init;
        };
        let Some(CodecParameters::Video(vp)) = &vtrack.codec_params else {
            break 'video_init;
        };
        let w = vp.width.unwrap_or(0) as u32;
        let h = vp.height.unwrap_or(0) as u32;
        let extradata = media::decoder_config(vp);
        let (name, dec) = match vp.codec {
            c if c == video_codec_ids::CODEC_ID_H264 => {
                match video::VideoDecoder::new_h264(w, h, extradata, prefs) {
                    Ok(d) => ("H.264", d),
                    Err(e) => {
                        log::warn!("failed to init H.264 decoder: {e}");
                        break 'video_init;
                    }
                }
            }
            c if c == video_codec_ids::CODEC_ID_HEVC => {
                match video::VideoDecoder::new_hevc(w, h, extradata, prefs) {
                    Ok(d) => ("H.265", d),
                    Err(e) => {
                        log::warn!("failed to init H.265 decoder: {e}");
                        break 'video_init;
                    }
                }
            }
            c if c == video_codec_ids::CODEC_ID_AV1 => {
                match video::VideoDecoder::new_av1(w, h, extradata, prefs) {
                    Ok(d) => ("AV1", d),
                    Err(e) => {
                        log::warn!("failed to init AV1 decoder: {e}");
                        break 'video_init;
                    }
                }
            }
            c if c == video_codec_ids::CODEC_ID_VP8 => {
                match video::VideoDecoder::new_vp8(w, h, extradata, prefs) {
                    Ok(d) => ("VP8", d),
                    Err(e) => {
                        log::warn!("failed to init VP8 decoder: {e}");
                        break 'video_init;
                    }
                }
            }
            c if c == video_codec_ids::CODEC_ID_VP9 => {
                match video::VideoDecoder::new_vp9(w, h, extradata, prefs) {
                    Ok(d) => ("VP9", d),
                    Err(e) => {
                        log::warn!("failed to init VP9 decoder: {e}");
                        break 'video_init;
                    }
                }
            }
            _ => {
                log::info!("unsupported video codec {:?}, skipping", vp.codec);
                break 'video_init;
            }
        };
        let is_hw = dec.is_hardware();
        video_duration = track_duration_secs(vtrack);
        log::info!(
            "video: {} {}x{} [{}] hwdec-current={} video-codec={}",
            name,
            w,
            h,
            dec.decoder_kind(),
            if is_hw { "hw" } else { "sw" },
            name
        );
        {
            let mut s = lock_status(&shared);
            s.video_codec = Some(name.to_string());
            s.video_hw = is_hw;
            s.video_width = w;
            s.video_height = h;
            s.video_fps = track_fps(vtrack);
            s.video_fallback = None;
        }
        video_state = Some(VideoDecodeState {
            track_id: vtrack.id,
            decoder: dec,
            time_base: vtrack.time_base.unwrap_or_default(),
            codec: VideoCodecKind::from_params(vp),
            need_keyframe: false,
            keyframe_wait: 0,
            stall_packets: 0,
            stall_since: None,
            resync_pts: None,
            drop_leading: false,
            hw_ever_output: false,
            rewind_to: None,
            last_sync_pts: None,
        });
    }

    shared
        .has_video
        .store(video_state.is_some(), Ordering::Release);
    if video_state.is_none() {
        let mut s = lock_status(&shared);
        s.video_codec = None;
        s.video_hw = false;
        s.video_width = 0;
        s.video_height = 0;
        s.video_fps = None;
        s.video_frames_sent = 0;
        s.video_fallback = None;
    }
    if audio_track.is_none() && video_state.is_none() {
        anyhow::bail!("no supported audio or video track in this file");
    }

    // Duration: prefer audio, fall back to video
    let mut duration: Option<Duration> = None;
    let mut track_id = u32::MAX;
    let mut decoder: Option<Box<dyn AudioDecoder>> = None;
    let mut resampler: Option<StreamResampler> = None;
    let mut audio_in_rate: Option<u32> = None;
    let mut audio_tb = TimeBase::default();

    if let Some(track) = audio_track {
        track_id = track.id;
        audio_tb = track.time_base.unwrap_or_default();
        let params = match &track.codec_params {
            Some(CodecParameters::Audio(p)) => p.clone(),
            _ => anyhow::bail!("audio track has no audio codec parameters"),
        };
        duration = match (track.num_frames, params.sample_rate) {
            (Some(frames), Some(rate)) if rate > 0 => {
                Some(Duration::from_secs_f64(frames as f64 / rate as f64))
            }
            _ => track_duration_secs(track),
        };
        decoder = Some(
            get_codecs()
                .make_audio_decoder(&params, &AudioDecoderOptions::default())
                .context("failed to create decoder")?,
        );
        audio_in_rate = Some(params.sample_rate.unwrap_or(out_rate));
        let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
        resampler = Some(rebuild_resampler(
            params.sample_rate.unwrap_or(out_rate),
            speed,
            out_rate,
            out_channels,
        )?);
    } else if let Some(vdur) = video_duration {
        duration = Some(vdur);
    }

    {
        let mut s = lock_status(&shared);
        s.state = PlaybackState::Buffering;
        s.duration = duration;
    }

    let mut seek_phase: Option<SeekPhase> = if let Some((target, serial)) = initial_seek {
        if let Some(ref mut vs) = video_state {
            vs.decoder.reset();
            vs.need_keyframe = true;
        }
        let seek_track_id = video_state
            .as_ref()
            .map(|vs| vs.track_id)
            .or((track_id != u32::MAX).then_some(track_id));
        let video_sync = video_state.as_ref().map(|vs| (vs.codec, vs.time_base));
        perform_seek(
            &mut *format,
            &mut decoder,
            seek_track_id,
            video_sync,
            target,
            serial,
            duration,
            &shared,
            flush_rx,
            out_rate,
        );
        if let Some(r) = &mut resampler {
            r.reset();
        }
        Some(SeekPhase::new(target, out_rate, out_channels))
    } else {
        Some(SeekPhase::new(Duration::ZERO, out_rate, out_channels))
    };

    let silence = vec![0.0; 1024 * out_channels];
    let push_silence_to = |target: Duration,
                           seek_base: Duration,
                           silence_pushed: &mut u64,
                           seek_phase: &mut Option<SeekPhase>| {
        let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
        let target_frames = (target.saturating_sub(seek_base).as_secs_f64() * out_rate as f64
            / speed as f64) as u64;
        while *silence_pushed < target_frames {
            let frames = (target_frames - *silence_pushed).min(1024) as usize;
            if let Some(action) = queue.enqueue(
                &silence[..frames * out_channels],
                cmd_rx,
                &shared,
                seek_phase,
            ) {
                return Some(action);
            }
            *silence_pushed += frames as u64;
        }
        None
    };

    let video_only = decoder.is_none();
    let mut silence_pushed: u64 = 0;
    let has_audio = decoder.is_some();

    let mut seek_base = initial_seek.map(|(t, _)| t).unwrap_or(Duration::ZERO);
    let mut max_video_pts = seek_base;

    loop {
        macro_rules! seek_to {
            ($target:expr, $serial:expr) => {{
                if let Some(vs) = &mut video_state {
                    vs.decoder.reset();
                    vs.need_keyframe = true;
                }
                shared.video_frames_sent.store(0, Ordering::Release);
                let seek_track_id = video_state
                    .as_ref()
                    .map(|vs| vs.track_id)
                    .or((track_id != u32::MAX).then_some(track_id));
                let video_sync = video_state.as_ref().map(|vs| (vs.codec, vs.time_base));
                perform_seek(
                    &mut *format,
                    &mut decoder,
                    seek_track_id,
                    video_sync,
                    $target,
                    $serial,
                    duration,
                    &shared,
                    flush_rx,
                    out_rate,
                );
                if let Some(rate) = audio_in_rate {
                    let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
                    resampler = Some(rebuild_resampler(rate, speed, out_rate, out_channels)?);
                }
                seek_phase = Some(SeekPhase::new($target, out_rate, out_channels));
                silence_pushed = 0;
                max_video_pts = $target;
                seek_base = $target;
            }};
        }

        if let Some(target) = video_state.as_mut().and_then(|vs| vs.rewind_to.take()) {
            log::warn!(
                "decoder swapped mid-stream; rewinding to last keyframe at {} ms",
                target.as_millis()
            );
            seek_to!(
                target,
                shared.seek_serial.fetch_add(1, Ordering::AcqRel) + 1
            );
            continue;
        }

        match drain_commands(cmd_rx, &shared) {
            CommandAction::Continue => {}
            CommandAction::Load(path) => return Ok(DecodeOutcome::Load(path)),
            CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
            CommandAction::Seek(target, serial) => seek_to!(target, serial),
        }

        let packet = match media::next_playback_packet(&mut *format) {
            Ok(Some(packet)) => packet,
            Ok(None) => {
                // End of stream: flush remaining audio or push silence (video-only).
                if has_audio {
                    if let Some(ref mut res) = resampler {
                        let flushed = res.flush()?;
                        if let Some(action) =
                            queue.enqueue(&flushed, cmd_rx, &shared, &mut seek_phase)
                        {
                            match action {
                                CommandAction::Load(path) => return Ok(DecodeOutcome::Load(path)),
                                CommandAction::Seek(t, s) => return Ok(DecodeOutcome::Seek(t, s)),
                                CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
                                CommandAction::Continue => {}
                            }
                        }
                    }
                } else if let Some(dur) = duration {
                    if let Some(action) =
                        (push_silence_to)(dur, seek_base, &mut silence_pushed, &mut seek_phase)
                    {
                        match action {
                            CommandAction::Load(p) => return Ok(DecodeOutcome::Load(p)),
                            CommandAction::Seek(target, serial) => {
                                return Ok(DecodeOutcome::Seek(target, serial));
                            }
                            CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
                            CommandAction::Continue => {}
                        }
                    }
                }
                // Flush any remaining video frames (B-frame reorder hold-back)
                if let Some(vs) = video_state.as_mut() {
                    let serial = shared.load_serial.load(Ordering::Acquire);
                    if let Ok(frames) = vs.decoder.finish() {
                        for mut fr in frames {
                            fr.load_serial = serial;
                            // Deliver with backpressure; handle commands while blocked
                            loop {
                                match video_tx.try_send(fr) {
                                    Ok(()) => {
                                        shared.video_frames_sent.fetch_add(1, Ordering::Release);
                                        break;
                                    }
                                    Err(TrySendError::Full(f)) => {
                                        fr = f;
                                        resume_after_preroll_timeout(&mut seek_phase, &shared);
                                        match drain_commands(cmd_rx, &shared) {
                                            CommandAction::Continue => {}
                                            CommandAction::Load(p) => {
                                                return Ok(DecodeOutcome::Load(p));
                                            }
                                            CommandAction::Seek(t, s) => {
                                                return Ok(DecodeOutcome::Seek(t, s));
                                            }
                                            CommandAction::Shutdown => {
                                                return Ok(DecodeOutcome::Shutdown);
                                            }
                                        }
                                        thread::sleep(Duration::from_millis(2));
                                    }
                                    Err(TrySendError::Disconnected(_)) => break,
                                }
                            }
                        }
                    }
                }
                if seek_phase.is_some() {
                    finish_preroll(&mut seek_phase, &shared);
                }
                return Ok(wait_until_queue_drained(
                    cmd_rx, &shared, flush_rx, video_tx,
                ));
            }
            Err(SymphoniaError::IoError(_)) => {
                // Real I/O error, not end-of-stream.
                let mut s = lock_status(&shared);
                s.state = PlaybackState::Error;
                s.error = Some("I/O error reading media".into());
                shared.is_playing.store(false, Ordering::Release);
                return Ok(DecodeOutcome::Idle);
            }
            Err(SymphoniaError::ResetRequired) => {
                if has_audio {
                    // Chained container (e.g. concatenated OGG streams).
                    // Re-select the audio track and recreate the decoder.
                    let track = media::track(&*format, TrackType::Audio)
                        .context("no supported audio track after reset")?;
                    track_id = track.id;
                    audio_tb = track.time_base.unwrap_or_default();
                    let params = match &track.codec_params {
                        Some(CodecParameters::Audio(p)) => p.clone(),
                        _ => anyhow::bail!("track has no audio codec parameters after reset"),
                    };
                    duration = match (track.num_frames, params.sample_rate) {
                        (Some(frames), Some(rate)) if rate > 0 => {
                            Some(Duration::from_secs_f64(frames as f64 / rate as f64))
                        }
                        _ => track_duration_secs(track),
                    };
                    decoder = Some(
                        get_codecs()
                            .make_audio_decoder(&params, &AudioDecoderOptions::default())
                            .context("failed to create decoder after reset")?,
                    );
                    audio_in_rate = Some(params.sample_rate.unwrap_or(out_rate));
                    let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
                    resampler = Some(rebuild_resampler(
                        params.sample_rate.unwrap_or(out_rate),
                        speed,
                        out_rate,
                        out_channels,
                    )?);
                }
                continue;
            }
            Err(err) => {
                let mut s = lock_status(&shared);
                s.state = PlaybackState::Error;
                s.error = Some(err.to_string());
                shared.is_playing.store(false, Ordering::Release);
                return Ok(DecodeOutcome::Idle);
            }
        };

        // Handle video packets
        if let Some(ref mut vs) = video_state {
            if packet.track_id == vs.track_id {
                let serial = shared.load_serial.load(Ordering::Acquire);
                let min_pts = seek_phase.as_ref().map(|p| p.target);
                handle_video_packet(vs, &packet, video_tx, serial, min_pts, &shared);

                // Video-only: push silence up to this packet's presentation
                // end so the audio clock reflects the video position.
                // Use a monotonic max (B-frame PTS can go backwards in decode
                // order). The end, not the start: the last frame's PTS is one
                // frame short of the track duration, so a PTS ceiling stops
                // the seekbar at duration-1frame and leaves ratio 1.0 seeking
                // past the last presentable sample.
                if video_only {
                    let pts_us = packet_pts_us(&packet, &vs.time_base);
                    let pkt_pts = Duration::from_micros(pts_us.max(0) as u64);
                    let pkt_end = match vs.time_base.calc_duration(packet.dur) {
                        Some(d) => pkt_pts + Duration::from_secs_f64(d.as_secs_f64()),
                        None => pkt_pts,
                    };
                    if pkt_end > max_video_pts {
                        max_video_pts = pkt_end;
                    }
                    // A video-only file is paced solely by the audio device
                    // draining the synthetic silence. While that queue is
                    // full no new packet arrives, so the packet handler never
                    // runs and the decoder's output is never collected: frames
                    // pile up unread, the preroll gate never sees them, and
                    // playback waits out its timeout. Collect frames here, at
                    // the point we would otherwise be blocked.
                    while seek_phase.is_some()
                        && !video_preroll_ok(&shared)
                        && lock_status(&shared).state == PlaybackState::Buffering
                        && queue.tx.len()
                            >= (out_rate as usize * out_channels * PREROLL_MS as usize) / 1000
                    {
                        let serial = shared.load_serial.load(Ordering::Acquire);
                        let min_pts = seek_phase.as_ref().map(|p| p.target);
                        let clock = seek_base
                            + Duration::from_secs_f64(
                                silence_pushed as f64 / out_rate as f64
                                    * f32::from_bits(
                                        shared.playback_rate_bits.load(Ordering::Acquire),
                                    ) as f64,
                            );
                        for frame in vs.decoder.drain_frames(clock, serial) {
                            if let Some(min) = min_pts {
                                if frame.pts + Duration::from_millis(500) < min {
                                    continue;
                                }
                            }
                            shared.video_frames_sent.fetch_add(1, Ordering::Release);
                            if video_tx.try_send(frame).is_err() {
                                log::trace!("preroll-wait: video_tx full, dropping frame");
                            }
                        }
                        resume_after_preroll_timeout(&mut seek_phase, &shared);
                        match drain_commands(cmd_rx, &shared) {
                            CommandAction::Continue => {}
                            CommandAction::Load(p) => return Ok(DecodeOutcome::Load(p)),
                            CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
                            CommandAction::Seek(t, s) => return Ok(DecodeOutcome::Seek(t, s)),
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                    if let Some(action) = (push_silence_to)(
                        max_video_pts,
                        seek_base,
                        &mut silence_pushed,
                        &mut seek_phase,
                    ) {
                        match action {
                            CommandAction::Load(p) => return Ok(DecodeOutcome::Load(p)),
                            CommandAction::Seek(target, serial) => seek_to!(target, serial),
                            CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
                            CommandAction::Continue => {}
                        }
                    }
                }

                // Preroll gate (checked after every video packet)
                if video_only {
                    if let Some(phase) = &seek_phase {
                        let min_samples =
                            (out_rate as usize * out_channels * PREROLL_MS as usize) / 1000;
                        let video_ok = video_preroll_ok(&shared);
                        let audio_ok = queue.tx.len() >= min_samples;
                        // Starting before the demuxer reaches the target would advance the
                        // injected-silence clock past the frames the decoder has produced, and
                        // the sink would race through the rest of the section to catch up.
                        let timed_out = phase.started.elapsed() > Duration::from_secs(5)
                            && max_video_pts >= phase.target;
                        if (audio_ok && video_ok) || timed_out {
                            finish_preroll(&mut seek_phase, &shared);
                        }
                    }
                }

                continue;
            }
        }

        // Non-video packet: skip if it's not our audio track.
        if packet.track_id != track_id {
            continue;
        }
        // Reaching here means we have an audio packet.
        let Some(ref mut dec) = decoder else { continue };
        let Some(ref mut res) = resampler else {
            continue;
        };

        let decoded = match dec.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => continue,
            Err(SymphoniaError::ResetRequired) => {
                dec.reset();
                continue;
            }
            Err(err) => {
                let mut s = lock_status(&shared);
                s.state = PlaybackState::Error;
                s.error = Some(err.to_string());
                shared.is_playing.store(false, Ordering::Release);
                return Ok(DecodeOutcome::Idle);
            }
        };

        let spec = decoded.spec();
        if audio_in_rate != Some(spec.rate()) {
            let speed = f32::from_bits(shared.playback_rate_bits.load(Ordering::Acquire));
            *res = rebuild_resampler(spec.rate(), speed, out_rate, out_channels)?;
            audio_in_rate = Some(spec.rate());
        }
        let in_channels = spec.channels().count().max(1);
        let mut f32_samples = vec![0.0; decoded.samples_interleaved()];
        decoded.copy_to_slice_interleaved(&mut f32_samples);

        let mut input = f32_samples.as_slice();
        if let Some(phase) = &mut seek_phase
            && !phase.audio_reached
        {
            let start = audio_tb.calc_time_saturating(packet.pts).as_secs_f64();
            let skip = ((phase.target.as_secs_f64() - start).max(0.0) * spec.rate() as f64).round()
                as usize;
            if skip >= input.len() / in_channels {
                continue;
            }
            input = &input[skip * in_channels..];
            phase.audio_reached = true;
        }
        let converted = res.process(input, in_channels)?;
        if let Some(action) = queue.enqueue(&converted, cmd_rx, &shared, &mut seek_phase) {
            match action {
                CommandAction::Continue => {}
                CommandAction::Load(path) => return Ok(DecodeOutcome::Load(path)),
                CommandAction::Shutdown => return Ok(DecodeOutcome::Shutdown),
                CommandAction::Seek(target, serial) => {
                    seek_to!(target, serial);
                    continue;
                }
            }
        }

        if let Some(phase) = &seek_phase {
            let audio_ok = phase.audio_reached && queue.tx.len() >= phase.min_samples;
            let video_ok = video_preroll_ok(&shared);
            let can_resume = if shared.has_video.load(Ordering::Acquire) {
                audio_ok && video_ok
            } else {
                audio_ok
            };
            let timed_out = phase.started.elapsed() > Duration::from_secs(5);
            // A timeout may only end the preroll once the audio has reached the target.
            // Otherwise playback starts from the middle of the section while the clock is
            // already at the target, and the output races (or plays the wrong audio) to
            // catch up. The EOF paths end preroll for tracks that never get there.
            if can_resume || (timed_out && phase.audio_reached) {
                finish_preroll(&mut seek_phase, &shared);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn perform_seek(
    format: &mut dyn symphonia::core::formats::FormatReader,
    decoder: &mut Option<Box<dyn AudioDecoder>>,
    seek_track_id: Option<u32>,
    video_sync: Option<(VideoCodecKind, TimeBase)>,
    target: Duration,
    serial: u64,
    duration: Option<Duration>,
    shared: &Arc<Shared>,
    flush_rx: &SampleReceiver,
    out_rate: u32,
) {
    let clamped = match duration {
        Some(d) if target > d => d,
        _ => target,
    };
    let time = Time::try_from_secs_f64(clamped.as_secs_f64()).unwrap_or(Time::ZERO);

    // A single user seek runs `perform_seek` twice: the command handler seeks
    // and returns `DecodeOutcome::Seek`, then the fresh decode thread re-seeks
    // to the same target on startup. The first pass clears `is_playing` via
    // `reset_audio_queue_and_clock`, so recording the intent unconditionally
    // would let the second pass read that cleared flag and record the seek as
    // "was paused" — the preroll gate then resumes into `Paused` and playback
    // never restarts. Keep an intent already recorded for an in-flight seek,
    // which also preserves an explicit pause the user made while buffering.
    if {
        let s = lock_status(shared);
        s.state != PlaybackState::Buffering
    } {
        let was_playing = shared.is_playing.load(Ordering::Acquire);
        shared.resume_intent.store(was_playing, Ordering::Release);
    }

    let seek = match (video_sync, seek_track_id) {
        (Some((codec, time_base)), Some(track_id)) => {
            seek_to_sync_sample(format, track_id, time_base, codec, time)
        }
        _ => media::seek(format, seek_track_id, time, SeekMode::Accurate),
    };

    match seek {
        Ok(_) => {
            if let Some(dec) = decoder {
                dec.reset();
            }
            reset_audio_queue_and_clock(shared, flush_rx);
            {
                let mut s = lock_status(shared);
                s.state = PlaybackState::Buffering;
                s.position = clamped;
            }
            if shared.seek_serial.load(Ordering::Acquire) == serial {
                let base = (clamped.as_secs_f64() * out_rate as f64) as u64;
                shared.base_media_frames.store(base, Ordering::Release);
            }
        }
        Err(err) => {
            let mut s = lock_status(shared);
            s.error = Some(format!("seek failed: {err}"));
        }
    }
}

enum CommandAction {
    Continue,
    Load(MediaSource),
    Seek(Duration, u64),
    Shutdown,
}

fn drain_commands(cmd_rx: &Receiver<Command>, shared: &Arc<Shared>) -> CommandAction {
    if shared
        .output_healthy
        .get()
        .is_some_and(|h| !h.load(Ordering::Acquire))
    {
        set_error(shared, "audio output unavailable");
        return CommandAction::Shutdown;
    }
    while let Ok(cmd) = cmd_rx.try_recv() {
        match apply_command(cmd, shared) {
            CommandAction::Continue => {}
            other => return other,
        }
    }
    CommandAction::Continue
}

fn apply_command(cmd: Command, shared: &Arc<Shared>) -> CommandAction {
    match cmd {
        Command::Load(path) => CommandAction::Load(path),
        Command::Seek(pos, serial) => CommandAction::Seek(pos, serial),

        Command::Play => {
            shared.resume_intent.store(true, Ordering::Release);
            let mut s = lock_status(shared);
            match s.state {
                PlaybackState::Paused => {
                    shared.is_playing.store(true, Ordering::Release);
                    s.state = PlaybackState::Playing;
                }
                PlaybackState::Buffering => {
                    shared.resume_intent.store(true, Ordering::Release);
                }
                PlaybackState::Ended => {
                    if let Some(source) = s.source.clone() {
                        return CommandAction::Load(source);
                    }
                }
                PlaybackState::Idle
                | PlaybackState::Loading
                | PlaybackState::Playing
                | PlaybackState::Error => {}
            }
            CommandAction::Continue
        }

        Command::Pause => {
            shared.resume_intent.store(false, Ordering::Release);
            shared.is_playing.store(false, Ordering::Release);
            let mut s = lock_status(shared);
            match s.state {
                PlaybackState::Playing => s.state = PlaybackState::Paused,
                PlaybackState::Buffering => {
                    shared.resume_intent.store(false, Ordering::Release);
                }
                _ => {}
            }
            CommandAction::Continue
        }

        Command::Toggle => {
            let mut s = lock_status(shared);
            match s.state {
                PlaybackState::Idle | PlaybackState::Loading | PlaybackState::Error => {
                    return CommandAction::Continue;
                }
                PlaybackState::Ended => {
                    if let Some(source) = s.source.clone() {
                        return CommandAction::Load(source);
                    }
                    return CommandAction::Continue;
                }
                PlaybackState::Playing => {
                    shared.resume_intent.store(false, Ordering::Release);
                    shared.is_playing.store(false, Ordering::Release);
                    s.state = PlaybackState::Paused;
                }
                PlaybackState::Paused => {
                    shared.resume_intent.store(true, Ordering::Release);
                    shared.is_playing.store(true, Ordering::Release);
                    s.state = PlaybackState::Playing;
                }
                PlaybackState::Buffering => {
                    let new_intent = !shared.resume_intent.load(Ordering::Acquire);
                    shared.resume_intent.store(new_intent, Ordering::Release);
                }
            }
            CommandAction::Continue
        }

        Command::SetVolume(v) => {
            let v = v.clamp(0.0, 2.0);
            shared
                .unmute_volume_bits
                .store(v.to_bits(), Ordering::Release);
            if !shared.muted.load(Ordering::Acquire) {
                shared.gain.set(v);
            }
            let mut s = lock_status(shared);
            s.volume = v;
            CommandAction::Continue
        }

        Command::SetMuted(m) => {
            shared.muted.store(m, Ordering::Release);
            if m {
                shared.gain.set(0.0);
            } else {
                let v = shared.unmute_volume_bits.load(Ordering::Acquire);
                shared.gain.set(f32::from_bits(v));
            }
            let mut s = lock_status(shared);
            s.muted = m;
            CommandAction::Continue
        }

        Command::ToggleMute => {
            let m = !shared.muted.load(Ordering::Acquire);
            shared.muted.store(m, Ordering::Release);
            if m {
                shared.gain.set(0.0);
            } else {
                let v = shared.unmute_volume_bits.load(Ordering::Acquire);
                shared.gain.set(f32::from_bits(v));
            }
            let mut s = lock_status(shared);
            s.muted = m;
            CommandAction::Continue
        }

        Command::SetVideoPrefs(prefs) => {
            shared
                .video_pref_bits
                .store(prefs.bits(), Ordering::Release);
            CommandAction::Continue
        }

        Command::Shutdown => CommandAction::Shutdown,
    }
}

fn reset_audio_queue_and_clock(shared: &Shared, flush_rx: &SampleReceiver) {
    shared.is_playing.store(false, Ordering::Release);
    flush_rx.clear(&shared.played_frames);
    shared.base_media_frames.store(0, Ordering::Release);
}

fn wait_until_queue_drained(
    cmd_rx: &Receiver<Command>,
    shared: &Arc<Shared>,
    flush_rx: &SampleReceiver,
    video_tx: &crossbeam_channel::Sender<video::DecodedVideoFrame>,
) -> DecodeOutcome {
    loop {
        match drain_commands(cmd_rx, shared) {
            CommandAction::Continue => {}
            CommandAction::Load(path) => return DecodeOutcome::Load(path),
            CommandAction::Seek(target, serial) => return DecodeOutcome::Seek(target, serial),
            CommandAction::Shutdown => return DecodeOutcome::Shutdown,
        }

        let audio_done = flush_rx.is_empty();
        let video_done = if shared.has_video.load(Ordering::Acquire) {
            video_tx.is_empty() && video_tx.len() == 0
        } else {
            true
        };
        if audio_done && video_done {
            if shared.has_video.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(300));
            }
            shared.is_playing.store(false, Ordering::Release);

            let mut s = lock_status(shared);
            s.state = PlaybackState::Ended;

            return DecodeOutcome::Idle;
        }

        thread::sleep(Duration::from_millis(10));
    }
}

/// Build a resampler whose output target is `out_rate / speed`, so the wall
/// clock consumes the media's audio in `1/speed` real seconds.
fn rebuild_resampler(
    in_rate: u32,
    speed: f32,
    out_rate: u32,
    out_channels: usize,
) -> anyhow::Result<StreamResampler> {
    let speed = speed.clamp(0.25, 4.0);
    let target = ((out_rate as f64) / speed as f64).round().max(8000.0) as u32;
    Ok(StreamResampler::new(in_rate, target, out_channels)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_video(
        path: &std::path::Path,
    ) -> (
        Box<dyn symphonia::core::formats::FormatReader>,
        u32,
        TimeBase,
        VideoCodecKind,
    ) {
        let format = open_media(path.into()).unwrap();
        let track = format
            .tracks()
            .iter()
            .find(|t| matches!(&t.codec_params, Some(CodecParameters::Video(_))))
            .cloned()
            .unwrap();
        let codec =
            VideoCodecKind::from_params(track.codec_params.as_ref().unwrap().video().unwrap());
        (format, track.id, track.time_base.unwrap(), codec)
    }

    /// Seeking must leave the demuxer on something a decoder can start from.
    ///
    /// This fixture is one GOP: its `stss` has a single entry, the keyframe at
    /// the head. A plain accurate seek to the middle lands on a P-picture, and
    /// with no later keyframe to wait for the video track then never produces
    /// another frame — playback carries on as audio only.
    #[test]
    fn seek_lands_on_a_sync_sample() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/bframes_single_gop_720p.mp4");
        if !path.exists() {
            eprintln!("fixture missing, skipping");
            return;
        }
        let (mut format, track_id, time_base, codec) = probe_video(&path);

        for secs in [0.0f64, 0.188, 1.0, 4.0, 7.0] {
            seek_to_sync_sample(
                &mut *format,
                track_id,
                time_base,
                codec,
                Time::try_from_secs_f64(secs).unwrap(),
            )
            .unwrap();

            let packet = format
                .next_packet()
                .unwrap()
                .expect("a packet should follow the seek");
            assert_eq!(packet.track_id, track_id);
            assert!(
                codec.packet_is_sync(&packet.data),
                "seek to {secs}s left the demuxer on a non-sync sample"
            );
        }
    }
}

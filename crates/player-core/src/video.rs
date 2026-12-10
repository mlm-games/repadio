use std::sync::Arc;

use web_time::Duration;

use anyhow::Result;
use repose_core::color::ColorInfo;

use crate::color::{
    avcc_color_info, fallback_color_info, hvcc_color_info, videoson_color_info, vpcc_color_info,
};
use videoson::{
    NalFormat, VideoCodecParams, VideoDecoder as VideoDecoderTrait, VideoDecoderOptions,
    VideoOutputFormat, codec_h264::H264Decoder, codec_h265::H265Decoder,
    codec_rav1d::Rav1dSafeDecoder, codec_vp8::Vp8Decoder, codec_vp9::Vp9Decoder,
};

#[cfg(all(feature = "hw", not(target_arch = "wasm32")))]
use baabaabaabaabababbababbaa::default_host;
#[cfg(feature = "hw")]
use baabaabaabaabababbababbaa::traits::VideoDecoderInputBoxed;
#[cfg(all(feature = "hw", not(target_arch = "wasm32")))]
use baabaabaabaabababbababbaa::traits::VideoDecoderOutputBoxed;
#[cfg(feature = "hw")]
use baabaabaabaabababbababbaa::{
    Dimensions, Error, VideoCodecId as HwCodecId, VideoDecoderConfig, VideoDescriptionFormat,
    VideoOutputMode,
};
#[cfg(feature = "hw")]
use bytes::Bytes;

#[derive(Debug, Clone)]
pub struct VideoStreamInfo {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub codec_name: &'static str,
}

/// Decoded frame in **NV12** layout, ready for GPU upload.
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    /// Packed luma: `width * height` bytes.
    pub y_plane: Arc<[u8]>,
    /// Packed chroma: `width * ceil(height/2)` bytes, U/V interleaved.
    pub uv_plane: Arc<[u8]>,
    pub pts: Duration,
    pub load_serial: u64,
    pub color_info: ColorInfo,
    /// Picture Order Count (display order index).
    /// Set by the H.265 decoder; `None` for other codecs/decodecs.
    pub poc: Option<i32>,
}

enum DecoderInner {
    Software(Box<dyn VideoDecoderTrait>),
    #[cfg(feature = "hw")]
    Hardware(Box<HwDecoder>),
}

/// Preferences controlling hardware vs software video decoding.
/// Sourced from UI settings; applied when a file's decoder is created.
#[derive(Debug, Clone, Copy)]
pub struct VideoDecoderPrefs {
    /// Try a hardware backend first (VAAPI/MediaCodec/WebCodecs).
    pub try_hw: bool,
    /// Allow software decoding, either directly or as fallback when
    /// hardware fails. When false, decoding is HW-only and fails if no
    /// hardware backend works.
    pub allow_sw: bool,
}

impl Default for VideoDecoderPrefs {
    fn default() -> Self {
        Self {
            try_hw: true,
            allow_sw: true,
        }
    }
}

impl VideoDecoderPrefs {
    pub fn hw_only() -> Self {
        Self {
            try_hw: true,
            allow_sw: false,
        }
    }

    pub(crate) fn bits(&self) -> u32 {
        (u32::from(self.try_hw)) | (u32::from(self.allow_sw) << 1)
    }

    pub(crate) fn from_bits(bits: u32) -> Self {
        Self {
            try_hw: bits & 1 != 0,
            allow_sw: bits & 2 != 0,
        }
    }
}

#[cfg(feature = "hw")]
struct HwDecoder {
    #[cfg(not(target_arch = "wasm32"))]
    input: Box<dyn VideoDecoderInputBoxed>,
    #[cfg(not(target_arch = "wasm32"))]
    output: Box<dyn VideoDecoderOutputBoxed>,
    #[cfg(not(target_arch = "wasm32"))]
    runtime: tokio::runtime::Runtime,
    #[cfg(target_arch = "wasm32")]
    input: Box<dyn VideoDecoderInputBoxed>,
    // Concrete wasm output: `try_frame_raw()` hands back raw `wasodecs`
    // frames for async `copyTo()`. Same-thread ownership, Miniter shape.
    #[cfg(target_arch = "wasm32")]
    output: baabaabaabaabababbababbaa::platform::wasm::WasmVideoDecoderOutput,
    /// Completed async `copyTo()` results, collected on the next drain.
    #[cfg(target_arch = "wasm32")]
    completed_copies_tx: std::sync::mpsc::Sender<PendingWasmCopy>,
    #[cfg(target_arch = "wasm32")]
    completed_copies_rx: std::sync::mpsc::Receiver<PendingWasmCopy>,
    nal_len_size: usize,
    pending_config: Option<Vec<u8>>,
    initial_config: Vec<u8>,
    /// First error seen while polling the output channel inside `decode()`.
    /// MediaCodec reports failures here as well as on `try_drain_hw_frames`;
    /// swallowing it would turn a hard failure into a silent stall.
    #[cfg(not(target_arch = "wasm32"))]
    output_error: Option<String>,
    /// `output_error` has already been handed to the caller as a hard failure.
    #[cfg(not(target_arch = "wasm32"))]
    output_error_reported: bool,
}

/// A completed async `copyTo()` from a WebCodecs hardware frame (wasm only).
/// Plain bytes: safe to hold anywhere. Same shape as Miniter's `PendingFrame`.
#[cfg(all(feature = "hw", target_arch = "wasm32"))]
struct PendingWasmCopy {
    data: Vec<u8>,
    width: u32,
    height: u32,
    format: baabaabaabaabababbababbaa::PixelFormat,
    pts: Duration,
}

#[cfg(all(feature = "hw", not(target_arch = "wasm32")))]
fn poll_hw_output(
    output: &mut Box<dyn VideoDecoderOutputBoxed>,
    output_error: &mut Option<String>,
    out: &mut Vec<baabaabaabaabababbababbaa::VideoFrame>,
) {
    loop {
        match output.try_frame() {
            Ok(Some(f)) => out.push(f),
            Ok(None) => break,
            Err(e) => {
                // Keep the first error: it is the decoder's own explanation
                // (MediaCodec codec errors land here) and becomes the
                // fallback reason shown to the user.
                if output_error.is_none() {
                    let msg = format!("{e:?}");
                    log::warn!("hw output channel error: {msg}");
                    *output_error = Some(msg);
                }
                break;
            }
        }
    }
}

/// `true` when a hardware decode error means the backend cannot carry on,
/// as opposed to a transient packet failure the next packet can clear.
///
/// Matched on the typed [`Error`] rather than its `Debug` text. Android reports
/// most real failures as `Error::Failure(MediaFailure { .. })`, a struct variant
/// whose name shares no substring with the legacy string list, so a substring
/// match would miss it and the fallback would never fire.
#[cfg(feature = "hw")]
fn hw_error_is_fatal(e: &baabaabaabaabababbababbaa::Error) -> bool {
    use baabaabaabaabababbababbaa::{Error, MediaFailureCode};
    match e {
        Error::Dropped | Error::NoBackend | Error::InvalidConfig(_) | Error::Unsupported => true,
        Error::Platform(_) => true,
        Error::Failure(f) => matches!(
            f.code,
            MediaFailureCode::UnsupportedOutputFormat
                | MediaFailureCode::CodecConfiguration
                | MediaFailureCode::DecoderUnavailable
                | MediaFailureCode::DecoderInitialization
                | MediaFailureCode::UnsupportedProfile
                | MediaFailureCode::UnsupportedCodec
                | MediaFailureCode::NoDecodableFrame
                | MediaFailureCode::Timeout
                | MediaFailureCode::BackendDisconnected
                | MediaFailureCode::InvalidContainer
        ),
    }
}

#[cfg(feature = "hw")]
impl HwDecoder {
    fn try_new(codec: HwCodecId, width: u32, height: u32, extradata: &[u8]) -> Option<Self> {
        if width == 0 || height == 0 {
            log::info!("HW decoder disabled for 0-sized stream, using SW");
            return None;
        }
        let description = if extradata.is_empty() {
            None
        } else {
            Some(Bytes::copy_from_slice(extradata))
        };
        let description_format = if extradata.is_empty() {
            None
        } else {
            // `extradata` here is the raw MP4 configuration record (avcC /
            // hvcC / av1C), not Annex-B: the Annex-B conversion only happens
            // per-packet in `decode()`.
            Some(match &codec {
                HwCodecId::H264 { .. } => VideoDescriptionFormat::AvcC,
                HwCodecId::Hevc => VideoDescriptionFormat::HvcC,
                HwCodecId::Av1 => VideoDescriptionFormat::Av1C,
                _ => VideoDescriptionFormat::CodecPrivate,
            })
        };
        // WASM (Miniter shape): request hardware frames and copy each to CPU
        // asynchronously via `spawn_local` in the drain below. `try_frame()`
        // with `Cpu` output is unsupported on wasm, and the async `frame()`
        // copy would stall the decode loop, so neither is used here.
        #[cfg(target_arch = "wasm32")]
        let output_mode = VideoOutputMode::PreferHardware;
        #[cfg(not(target_arch = "wasm32"))]
        let output_mode = VideoOutputMode::Cpu;
        let config = VideoDecoderConfig {
            codec: codec.clone(),
            resolution: Some(Dimensions::new(width, height)),
            description,
            description_format,
            hardware_acceleration: Some(true),
            output_mode,
            color: None,
        };
        let (initial_config, nal_len_size) = match &codec {
            HwCodecId::H264 { .. } => (
                parse_avcc(extradata),
                parse_nal_length_size(extradata) as usize,
            ),
            HwCodecId::Hevc => (
                parse_hvcc(extradata),
                parse_nal_length_size_hevc(extradata) as usize,
            ),
            _ => (Vec::new(), 0),
        };
        let pending_config = if initial_config.is_empty() {
            None
        } else {
            Some(initial_config.clone())
        };
        #[cfg(target_arch = "wasm32")]
        {
            // WASM (Miniter shape): decode + `copyTo` happen on the calling
            // thread, so WebCodecs objects are created and used on the same
            // thread. The concrete output type is kept (not boxed) so the
            // drain can call `try_frame_raw()`. `Host::create_video_decoder`
            // returns opaque impl-trait types, so go through the concrete
            // wasm constructor instead.
            let (input, output) = baabaabaabaabababbababbaa::platform::wasm::WebCodecsHost::new()
                .create_video_decoder(config)
                .ok()?;
            let (completed_copies_tx, completed_copies_rx) = std::sync::mpsc::channel();
            return Some(Self {
                input: Box::new(input) as Box<dyn VideoDecoderInputBoxed>,
                output,
                completed_copies_tx,
                completed_copies_rx,
                nal_len_size,
                pending_config,
                initial_config,
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = default_host();
            let (input, output) = host.create_video_decoder(config).ok()?;
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .ok()?;
            Some(Self {
                input: Box::new(input) as Box<dyn VideoDecoderInputBoxed>,
                output: Box::new(output) as Box<dyn VideoDecoderOutputBoxed>,
                runtime,
                nal_len_size,
                pending_config,
                initial_config,
                output_error: None,
                output_error_reported: false,
            })
        }
    }

    fn decode(
        &mut self,
        data: &[u8],
        pts: Duration,
        is_sync: bool,
        pre_drain: &mut Vec<baabaabaabaabababbababbaa::VideoFrame>,
    ) -> Result<(), baabaabaabaabababbababbaa::Error> {
        // Miniter shape: drain available frames BEFORE submitting, so the
        // decoder never sits with all input buffers queued and none released
        // (observed: 121 in-flight, zero output, zero error on MediaCodec).
        // Drained frames are returned for the caller to convert + stash;
        // errors are non-fatal.
        #[cfg(not(target_arch = "wasm32"))]
        poll_hw_output(&mut self.output, &mut self.output_error, pre_drain);
        #[cfg(target_arch = "wasm32")]
        {
            let _ = pre_drain;
        }
        // A non-zero `nal_len_size` means the packet came out of a length-prefixed
        // container, so it is always converted. Sniffing the first bytes for a
        // start code cannot be trusted here: an AVCC length prefix of 0x000001xx
        // makes a packet open with `00 00 01`, which is indistinguishable from
        // Annex-B framing by inspection. A 720p file whose pictures average a
        // few hundred bytes hits that on roughly one packet in five, and the
        // untouched packet then reaches the decoder as length-prefixed bytes
        // where Annex-B is expected — it reads the high length byte as a NAL
        // header and fails the whole stream.
        let mut payload: Vec<u8> = if self.nal_len_size > 0 {
            avcc_to_annexb_with_len(data, self.nal_len_size)
        } else {
            data.to_vec()
        };
        let mut send_sync = is_sync;
        if let Some(cfg) = self.pending_config.take() {
            // Prepend SPS/PPS as SEPARATE Annex-B units: some decoders only
            // start emitting once parameter sets arrive in-band even when
            // csd-0 was provided at configure time. `parse_avcc` already
            // emits each unit with its own start code; `avcc_to_annexb_*`
            // does the same for packet data, so no extra separator is needed
            // (a stray zero unit would fuse with the following NALU).
            let mut prefixed = Vec::with_capacity(cfg.len() + payload.len());
            prefixed.extend_from_slice(&cfg);
            prefixed.extend_from_slice(&payload);
            payload = prefixed;
            send_sync = true;
        }
        let pkt = baabaabaabaabababbababbaa::EncodedVideoPacket {
            payload: Bytes::from(payload),
            timestamp: pts,
            keyframe: send_sync,
        };
        let res = self.input.decode(pkt);
        // Miniter shape: drain again right after submitting, so a decoder
        // that emits synchronously (output ready as soon as input lands)
        // surfaces the frame on this packet's drain instead of lagging.
        #[cfg(not(target_arch = "wasm32"))]
        poll_hw_output(&mut self.output, &mut self.output_error, pre_drain);
        res
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn try_drain_hw_frames(
        &mut self,
    ) -> Result<Vec<baabaabaabaabababbababbaa::VideoFrame>, baabaabaabaabababbababbaa::Error> {
        let mut out = Vec::new();
        loop {
            match self.output.try_frame() {
                Ok(Some(f)) => out.push(f),
                Ok(None) => break,
                Err(e) => {
                    // Propagate HW errors so the VideoDecoder can fall back to SW.
                    // VAAPI mapping failures arriving as `Platform("Only linear ...")`
                    // surface here.
                    return Err(e);
                }
            }
        }
        // `poll_hw_output` runs inside `send_packet`, so a failure raised there
        // is already off the channel by the time we drain. Hand it on once as a
        // hard error, or the caller sees a healthy decoder that produces
        // nothing and plays to the end black.
        if !self.output_error_reported {
            if let Some(msg) = self.output_error.clone() {
                self.output_error_reported = true;
                return Err(Error::Platform(msg));
            }
        }
        Ok(out)
    }

    /// WASM drain (Miniter shape): `try_frame()` with `Cpu` output is
    /// unsupported on wasm, so pull raw hardware frames with `try_frame_raw()`
    /// and copy each to CPU asynchronously via `spawn_local`. Completed copies
    /// land in `completed_copies_*` and are collected below on the next drain.
    /// Failures surface as HW errors so the caller falls back to SW (same
    /// contract as the native drain).
    #[cfg(target_arch = "wasm32")]
    fn try_drain_hw_frames(
        &mut self,
    ) -> Result<Vec<baabaabaabaabababbababbaa::VideoFrame>, baabaabaabaabababbababbaa::Error> {
        use baabaabaabaabababbababbaa::{Dimensions, VideoFrame, VideoPlanes};

        while let Some(raw) = self.output.try_frame_raw()? {
            let width = raw.display_width().max(1);
            let height = raw.display_height().max(1);
            let pts = raw.timestamp();
            let format = match raw.format() {
                Some(web_sys::VideoPixelFormat::I420) | Some(web_sys::VideoPixelFormat::I420a) => {
                    baabaabaabaabababbababbaa::PixelFormat::Yuv420p
                }
                Some(web_sys::VideoPixelFormat::Nv12) => {
                    baabaabaabaabababbababbaa::PixelFormat::Nv12
                }
                Some(other) => {
                    log::warn!("hw unsupported pixel format {other:?}");
                    raw.close();
                    continue;
                }
                None => baabaabaabaabababbababbaa::PixelFormat::Nv12,
            };
            let tx = self.completed_copies_tx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                match raw.copy_to_cpu().await {
                    Ok(data) => {
                        let _ = tx.send(PendingWasmCopy {
                            data,
                            width,
                            height,
                            format,
                            pts,
                        });
                    }
                    Err(e) => log::warn!("hw copy_to_cpu failed: {e:?}"),
                }
            });
        }
        let mut out = Vec::new();
        while let Ok(f) = self.completed_copies_rx.try_recv() {
            out.push(VideoFrame {
                dimensions: Dimensions::new(f.width, f.height),
                format: f.format,
                timestamp: f.pts,
                planes: VideoPlanes::Cpu(f.data),
                color: None,
            });
        }
        Ok(out)
    }

    /// First error reported by the output channel while polling inside
    /// `decode()`; the decoder's own explanation for abandoning it.
    fn output_error(&self) -> Option<&str> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.output_error.as_deref()
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }

    fn flush(&mut self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.runtime
                .block_on(self.input.flush())
                .map_err(|e| anyhow::anyhow!("hw flush: {e:?}"))?;
        }
        // WASM: WebCodecs `flush()` is async and there is no executor on the
        // decode worker. Miniter never flushes the HW decoder mid-stream
        // either; EOS output arrives via normal drains, and `reset()` below
        // recreates decoder state on seek. No-op by design.
        Ok(())
    }

    fn reset(&mut self) {
        let _ = self.flush();
        if !self.initial_config.is_empty() {
            self.pending_config = Some(self.initial_config.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        loop {
            match self.output.try_frame() {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(e) => {
                    // Keep it: this is the decoder reporting why it died, and
                    // dropping it turns a hard failure into a silent stall.
                    if self.output_error.is_none() {
                        self.output_error = Some(format!("{e:?}"));
                    }
                    break;
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Drop anything already queued or in flight. Drained raw frames
            // close on drop; completed copies are stale for the new segment.
            // WebCodecs has no synchronous reset; the next keyframe (whose
            // Annex-B config `decode()` re-prefixes via `pending_config`)
            // restarts prediction cleanly, same as Miniter.
            while matches!(self.output.try_frame_raw(), Ok(Some(_))) {}
            while self.completed_copies_rx.try_recv().is_ok() {}
        }
    }
}

#[cfg(feature = "hw")]
fn hw_frame_to_decoded(
    mut frame: baabaabaabaabababbababbaa::VideoFrame,
    fallback_pts: Duration,
    load_serial: u64,
    color_info: ColorInfo,
) -> Option<DecodedVideoFrame> {
    // Ensure CPU accessible (copies DmaBuf/WebCodecs hardware buffers)
    if frame.is_hardware() {
        if frame.ensure_cpu().is_err() {
            log::warn!("hw frame ensure_cpu failed");
            return None;
        }
    }
    let w = frame.dimensions.width;
    let h = frame.dimensions.height;
    let pts = if frame.timestamp != Duration::ZERO {
        frame.timestamp
    } else {
        fallback_pts
    };
    // `VideoPlanes::Cpu(Vec<u8>)` holds packed planes according to `frame.format`
    let data = match &frame.planes {
        baabaabaabaabababbababbaa::VideoPlanes::Cpu(v) => v.clone(),
        baabaabaabaabababbababbaa::VideoPlanes::Hardware(_) => {
            log::warn!("hw frame still hardware after ensure_cpu");
            return None;
        }
    };
    let (y_plane, uv_plane) = match frame.format {
        baabaabaabaabababbababbaa::PixelFormat::Nv12 => {
            let y_size = (w as usize) * (h as usize);
            let uv_row = ((w as usize + 1) / 2) * 2;
            let uv_size = uv_row * ((h as usize + 1) / 2);
            if data.len() < y_size + uv_size {
                log::warn!("hw Nv12 frame too short");
                return None;
            }
            let y = &data[0..y_size];
            let uv = &data[y_size..y_size + uv_size];
            (
                Arc::<[u8]>::from(y.to_vec()),
                Arc::<[u8]>::from(uv.to_vec()),
            )
        }
        baabaabaabaabababbababbaa::PixelFormat::Yuv420p => {
            let y_size = (w as usize) * (h as usize);
            let uv_w = (w as usize + 1) / 2;
            let uv_h = (h as usize + 1) / 2;
            let u_size = uv_w * uv_h;
            let v_size = u_size;
            if data.len() < y_size + u_size + v_size {
                log::warn!("hw Yuv420p frame too short");
                return None;
            }
            let y = &data[0..y_size];
            let u = &data[y_size..y_size + u_size];
            let v = &data[y_size + u_size..y_size + u_size + v_size];
            let mut uv = Vec::with_capacity(u_size * 2);
            for i in 0..u_size {
                uv.push(u[i]);
                uv.push(v[i]);
            }
            (Arc::<[u8]>::from(y.to_vec()), Arc::<[u8]>::from(uv))
        }
        _ => {
            log::warn!("hw unsupported pixel format {:?}", frame.format);
            return None;
        }
    };
    Some(DecodedVideoFrame {
        width: w,
        height: h,
        y_plane,
        uv_plane,
        pts,
        load_serial,
        color_info,
        poc: None,
    })
}

enum FallbackCodec {
    H264,
    H265,
    Av1,
    Vp8,
    Vp9,
}

/// Upper bound on the decoded-frame hold-back.
///
/// `max_num_reorder_frames` is a `u(32)` in the SPS, so a malformed or
/// absurd value must not turn into an unbounded video latency.
const MAX_REORDER_DEPTH: usize = 16;

/// How many decoded frames `drain_frames` must hold back before it can be sure
/// no earlier-PTS frame is still coming (H.264 §7.4.3):
/// `vui_parameters_present_flag` → `bitstream_restriction` →
/// `max_num_reorder_frames`, which is the number of pictures the DPB may
/// release out of display order.
///
/// `0` when the stream does not say, which is also the value for every other
/// codec: videoson emits VP8/VP9/AV1 and H.265 in display order already, so a
/// hold-back would only add latency. `test_pts_monotonic` pins the H.265 case.
fn avcc_reorder_depth(extradata: &[u8]) -> usize {
    videoson::codec_h264::avcc_reorder_depth(extradata)
        .unwrap_or(0)
        .min(MAX_REORDER_DEPTH)
}

pub struct VideoDecoder {
    inner: DecoderInner,

    reorder: Vec<DecodedVideoFrame>,
    fallback: Option<(FallbackCodec, u32, u32, Vec<u8>)>,
    /// Exact reason the hardware backend was abandoned, kept so it can be
    /// shown to the user instead of only reaching the log.
    fallback_reason: Option<String>,
    /// Colour read once from the codec configuration record, so hardware and
    /// software frames of the same stream render identically.
    color_info: ColorInfo,
    /// Frames that may still be overtaken by an earlier-PTS picture, so they
    /// stay in `reorder` instead of being handed on out of display order.
    reorder_depth: usize,
}

impl VideoDecoder {
    /// `true` if this instance is using a hardware backend (`vaapi`/`mediacodec`/`webcodecs`), `false` for `videoson` software.
    /// Cheap to call; useful for `PlayerSnapshot` / `mpv`-like `hwdec-current` property.
    pub fn is_hardware(&self) -> bool {
        #[cfg(feature = "hw")]
        {
            matches!(self.inner, DecoderInner::Hardware(_))
        }
        #[cfg(not(feature = "hw"))]
        {
            false
        }
    }

    /// How long this backend may legitimately produce nothing after being fed
    /// packets before the stall watchdog treats it as dead.
    ///
    /// VAAPI builds its `VAContext` lazily, on the first packet of a stream,
    /// and that call blocks for seconds on drivers that have to bring up the
    /// hardware path — measured at a consistent 5.0-5.4s here across H.264,
    /// HEVC and 4K, against a 5.4s spread while the machine's load average
    /// swung from 4 to 18, so it is a fixed setup cost rather than work. A
    /// flat two-second floor therefore demoted every file to software decode
    /// (`vf` 605 -> 342 on 1080p60 H.264, 294 -> 22 on HEVC) and was the
    /// reason sparse-keyframe seeks took tens of seconds. VAAPI also reports
    /// real failures through `try_drain_hw_frames`, so it does not need the
    /// watchdog to catch them.
    ///
    /// MediaCodec and WebCodecs genuinely fail silently — packets accepted,
    /// zero output, zero error — and there the short window is the point.
    pub fn stall_watchdog_floor(&self, proven: bool) -> std::time::Duration {
        if proven {
            return std::time::Duration::from_millis(super::HW_STALL_MIN_MS_PROVEN as u64);
        }
        #[cfg(all(feature = "hw", target_os = "linux"))]
        {
            std::time::Duration::from_millis(20_000)
        }
        #[cfg(not(all(feature = "hw", target_os = "linux")))]
        {
            std::time::Duration::from_millis(super::HW_STALL_MIN_MS_COLD as u64)
        }
    }

    pub fn decoder_kind(&self) -> &'static str {
        if self.is_hardware() { "hw" } else { "sw" }
    }
}

impl VideoDecoder {
    fn software_fallback_h264(
        width: u32,
        height: u32,
        extradata: &[u8],
    ) -> Result<Box<dyn VideoDecoderTrait>> {
        let nal_length_size = parse_nal_length_size(extradata);
        let params = VideoCodecParams {
            codec: videoson::CodecType::H264,
            coded_width: width,
            coded_height: height,
            extradata: extradata.to_vec(),
            nal_format: Some(NalFormat::Avcc {
                nal_len_size: nal_length_size,
            }),
        };
        let opts = VideoDecoderOptions {
            verify: false,
            output_format: VideoOutputFormat::Nv12,
            tolerate_truncated_chroma: false,
            ..Default::default()
        };
        let inner = H264Decoder::try_new(&params, &opts)
            .map_err(|e| anyhow::anyhow!("videoson H.264 init: {e:?}"))?;
        Ok(Box::new(inner))
    }

    pub fn new_h264(
        width: u32,
        height: u32,
        extradata: &[u8],
        prefs: VideoDecoderPrefs,
    ) -> Result<Self> {
        let color_info = avcc_color_info(extradata);
        let reorder_depth = avcc_reorder_depth(extradata);
        #[cfg(feature = "hw")]
        {
            if prefs.try_hw {
                if let Some(hw) = HwDecoder::try_new(
                    HwCodecId::H264 {
                        profile: None,
                        level: None,
                    },
                    width,
                    height,
                    extradata,
                ) {
                    log::info!(
                        "video: H.264 HW decoder selected [hw] hwdec-current=hw video-codec=H.264 width={width} height={height} extradata={} avcC-present={}",
                        extradata.len(),
                        !extradata.is_empty()
                    );
                    return Ok(Self {
                        inner: DecoderInner::Hardware(Box::new(hw)),
                        color_info,
                        fallback_reason: None,
                        reorder: Vec::new(),
                        reorder_depth,
                        fallback: if prefs.allow_sw {
                            Some((FallbackCodec::H264, width, height, extradata.to_vec()))
                        } else {
                            None
                        },
                    });
                } else if prefs.allow_sw {
                    log::info!("video: H.264 HW unavailable, using SW [sw]");
                } else {
                    anyhow::bail!("H.264 hardware decoder unavailable and software is disabled");
                }
            }
        }
        if !prefs.allow_sw {
            anyhow::bail!("H.264 hardware is disabled and software is disabled");
        }
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_h264(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth,
            fallback: None,
            fallback_reason: None,
        })
    }

    fn software_fallback_av1(
        width: u32,
        height: u32,
        extradata: &[u8],
    ) -> Result<Box<dyn VideoDecoderTrait>> {
        let params = VideoCodecParams {
            codec: videoson::CodecType::AV1,
            coded_width: width,
            coded_height: height,
            extradata: extradata.to_vec(),
            nal_format: None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let threads = Some(std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)));
        #[cfg(target_arch = "wasm32")]
        let threads = None;
        let opts = VideoDecoderOptions {
            verify: false,
            output_format: VideoOutputFormat::Nv12,
            tolerate_truncated_chroma: false,
            threads,
            ..Default::default()
        };
        let inner = Rav1dSafeDecoder::try_new(&params, &opts)
            .map_err(|e| anyhow::anyhow!("videoson AV1 init: {e:?}"))?;
        Ok(Box::new(inner))
    }

    pub fn new_av1(
        width: u32,
        height: u32,
        extradata: &[u8],
        prefs: VideoDecoderPrefs,
    ) -> Result<Self> {
        let color_info = fallback_color_info();
        #[cfg(feature = "hw")]
        {
            if prefs.try_hw {
                if let Some(hw) = HwDecoder::try_new(HwCodecId::Av1, width, height, extradata) {
                    log::info!(
                        "video: AV1 HW decoder selected [hw] hwdec-current=hw video-codec=AV1 width={width} height={height} extradata={} av1C-present={}",
                        extradata.len(),
                        !extradata.is_empty()
                    );
                    return Ok(Self {
                        inner: DecoderInner::Hardware(Box::new(hw)),
                        color_info,
                        fallback_reason: None,
                        reorder: Vec::new(),
                        reorder_depth: 0,
                        fallback: if prefs.allow_sw {
                            Some((FallbackCodec::Av1, width, height, extradata.to_vec()))
                        } else {
                            None
                        },
                    });
                } else if prefs.allow_sw {
                    log::info!("video: AV1 HW unavailable, using SW [sw]");
                } else {
                    anyhow::bail!("AV1 hardware decoder unavailable and software is disabled");
                }
            }
        }
        if !prefs.allow_sw {
            anyhow::bail!("AV1 hardware is disabled and software is disabled");
        }
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_av1(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth: 0,
            fallback: None,
            fallback_reason: None,
        })
    }

    fn software_fallback_vp8(
        width: u32,
        height: u32,
        extradata: &[u8],
    ) -> Result<Box<dyn VideoDecoderTrait>> {
        let params = VideoCodecParams {
            codec: videoson::CodecType::VP8,
            coded_width: width,
            coded_height: height,
            extradata: extradata.to_vec(),
            nal_format: None,
        };
        let opts = VideoDecoderOptions {
            verify: false,
            output_format: VideoOutputFormat::Nv12,
            tolerate_truncated_chroma: false,
            ..Default::default()
        };
        let inner = Vp8Decoder::try_new(&params, &opts)
            .map_err(|e| anyhow::anyhow!("videoson VP8 init: {e:?}"))?;
        Ok(Box::new(inner))
    }

    pub fn new_vp8(
        width: u32,
        height: u32,
        extradata: &[u8],
        prefs: VideoDecoderPrefs,
    ) -> Result<Self> {
        let color_info = fallback_color_info();
        #[cfg(feature = "hw")]
        {
            if prefs.try_hw {
                if let Some(hw) = HwDecoder::try_new(HwCodecId::Vp8, width, height, extradata) {
                    log::info!(
                        "video: VP8 HW decoder selected [hw] hwdec-current=hw video-codec=VP8 width={width} height={height} extradata={}",
                        extradata.len()
                    );
                    return Ok(Self {
                        inner: DecoderInner::Hardware(Box::new(hw)),
                        color_info,
                        fallback_reason: None,
                        reorder: Vec::new(),
                        reorder_depth: 0,
                        fallback: if prefs.allow_sw {
                            Some((FallbackCodec::Vp8, width, height, extradata.to_vec()))
                        } else {
                            None
                        },
                    });
                } else if prefs.allow_sw {
                    log::info!("video: VP8 HW unavailable, using SW [sw]");
                } else {
                    anyhow::bail!("VP8 hardware decoder unavailable and software is disabled");
                }
            }
        }
        if !prefs.allow_sw {
            anyhow::bail!("VP8 hardware is disabled and software is disabled");
        }
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_vp8(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth: 0,
            fallback: None,
            fallback_reason: None,
        })
    }

    fn software_fallback_vp9(
        width: u32,
        height: u32,
        extradata: &[u8],
    ) -> Result<Box<dyn VideoDecoderTrait>> {
        let params = VideoCodecParams {
            codec: videoson::CodecType::VP9,
            coded_width: width,
            coded_height: height,
            extradata: extradata.to_vec(),
            nal_format: None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let threads = Some(std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)));
        #[cfg(target_arch = "wasm32")]
        let threads = None;
        let opts = VideoDecoderOptions {
            verify: false,
            output_format: VideoOutputFormat::Nv12,
            tolerate_truncated_chroma: false,
            threads,
            ..Default::default()
        };
        let inner = Vp9Decoder::try_new(&params, &opts)
            .map_err(|e| anyhow::anyhow!("videoson VP9 init: {e:?}"))?;
        Ok(Box::new(inner))
    }

    pub fn new_vp9(
        width: u32,
        height: u32,
        extradata: &[u8],
        prefs: VideoDecoderPrefs,
    ) -> Result<Self> {
        let color_info = vpcc_color_info(extradata);
        #[cfg(feature = "hw")]
        {
            if prefs.try_hw {
                if let Some(hw) = HwDecoder::try_new(HwCodecId::Vp9, width, height, extradata) {
                    log::info!(
                        "video: VP9 HW decoder selected [hw] hwdec-current=hw video-codec=VP9 width={width} height={height} extradata={}",
                        extradata.len()
                    );
                    return Ok(Self {
                        inner: DecoderInner::Hardware(Box::new(hw)),
                        color_info,
                        fallback_reason: None,
                        reorder: Vec::new(),
                        reorder_depth: 0,
                        fallback: if prefs.allow_sw {
                            Some((FallbackCodec::Vp9, width, height, extradata.to_vec()))
                        } else {
                            None
                        },
                    });
                } else if prefs.allow_sw {
                    log::info!("video: VP9 HW unavailable, using SW [sw]");
                } else {
                    anyhow::bail!("VP9 hardware decoder unavailable and software is disabled");
                }
            }
        }
        if !prefs.allow_sw {
            anyhow::bail!("VP9 hardware is disabled and software is disabled");
        }
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_vp9(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth: 0,
            fallback: None,
            fallback_reason: None,
        })
    }

    pub fn new_hevc_software(width: u32, height: u32, extradata: &[u8]) -> Result<Self> {
        let color_info = hvcc_color_info(extradata);
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_hevc(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth: 0,
            fallback: None,
            fallback_reason: None,
        })
    }

    fn software_fallback_hevc(
        width: u32,
        height: u32,
        extradata: &[u8],
    ) -> Result<Box<dyn VideoDecoderTrait>> {
        let nal_len_size = parse_nal_length_size_hevc(extradata);
        let params = VideoCodecParams {
            codec: videoson::CodecType::H265,
            coded_width: width,
            coded_height: height,
            extradata: extradata.to_vec(),
            nal_format: Some(NalFormat::Hvcc { nal_len_size }),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let threads = Some(std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)));
        #[cfg(target_arch = "wasm32")]
        let threads = None;
        let opts = VideoDecoderOptions {
            verify: false,
            output_format: VideoOutputFormat::Nv12,
            tolerate_truncated_chroma: false,
            threads,
            ..Default::default()
        };
        let inner = H265Decoder::try_new(&params, &opts)
            .map_err(|e| anyhow::anyhow!("videoson H.265 init: {e:?}"))?;
        Ok(Box::new(inner))
    }

    pub fn new_hevc(
        width: u32,
        height: u32,
        extradata: &[u8],
        prefs: VideoDecoderPrefs,
    ) -> Result<Self> {
        let color_info = hvcc_color_info(extradata);
        #[cfg(feature = "hw")]
        {
            if prefs.try_hw {
                if let Some(hw) = HwDecoder::try_new(HwCodecId::Hevc, width, height, extradata) {
                    log::info!(
                        "video: HEVC HW decoder selected [hw] hwdec-current=hw video-codec=HEVC width={width} height={height} extradata={} hvcC-present={}",
                        extradata.len(),
                        !extradata.is_empty()
                    );
                    return Ok(Self {
                        inner: DecoderInner::Hardware(Box::new(hw)),
                        color_info,
                        fallback_reason: None,
                        reorder: Vec::new(),
                        reorder_depth: 0,
                        fallback: if prefs.allow_sw {
                            Some((FallbackCodec::H265, width, height, extradata.to_vec()))
                        } else {
                            None
                        },
                    });
                } else if prefs.allow_sw {
                    log::info!("video: HEVC HW unavailable, using SW [sw]");
                } else {
                    anyhow::bail!("HEVC hardware decoder unavailable and software is disabled");
                }
            }
        }
        if !prefs.allow_sw {
            anyhow::bail!("HEVC hardware is disabled and software is disabled");
        }
        Ok(Self {
            inner: DecoderInner::Software(Self::software_fallback_hevc(width, height, extradata)?),
            color_info,
            reorder: Vec::new(),
            reorder_depth: 0,
            fallback: None,
            fallback_reason: None,
        })
    }

    pub fn send_packet(
        &mut self,
        data: &[u8],
        pts_us: i64,
        is_sync: bool,
        load_serial: u64,
    ) -> Result<()> {
        match &mut self.inner {
            DecoderInner::Software(inner) => {
                let packet = videoson::Packet {
                    track_id: 0,
                    pts: Some(pts_us),
                    dts: None,
                    duration: None,
                    is_sync,
                    data: data.to_vec(),
                };
                inner.send_packet(&packet).map_err(|e| {
                    log::warn!(
                        "videoson send failed: len={} is_sync={} pts={}: {e:?}",
                        data.len(),
                        is_sync,
                        pts_us
                    );
                    anyhow::anyhow!("videoson send: {e:?}")
                })
            }
            #[cfg(feature = "hw")]
            DecoderInner::Hardware(hw) => {
                let pts = Duration::from_micros(pts_us.max(0) as u64);
                // Miniter shape: drain-before-submit inside decode; convert
                // stashed frames here where `load_serial` is known.
                let mut pre: Vec<baabaabaabaabababbababbaa::VideoFrame> = Vec::new();
                let res = hw.decode(data, pts, is_sync, &mut pre);
                // Read while `hw` is still the live borrow: this is the
                // decoder's own explanation for why it stopped producing.
                let backend_error = hw.output_error().map(str::to_string);
                for f in pre {
                    if let Some(decoded) = hw_frame_to_decoded(f, pts, load_serial, self.color_info)
                    {
                        self.reorder.push(decoded);
                    }
                }
                if let Err(e) = &res {
                    if hw_error_is_fatal(e) || backend_error.is_some() {
                        let mut msg = format!("hardware decode error: {e:?}");
                        if let Some(be) = &backend_error {
                            msg.push_str(&format!("; decoder output channel: {be}"));
                        }
                        if let Some((codec, w, h, extradata)) = self.fallback.take() {
                            log::warn!("{msg}, falling back to SW");
                            self.fallback_reason = Some(msg);
                            let sw: Box<dyn VideoDecoderTrait> = match codec {
                                FallbackCodec::H264 => {
                                    Self::software_fallback_h264(w, h, &extradata)?
                                }
                                FallbackCodec::H265 => {
                                    Self::software_fallback_hevc(w, h, &extradata)?
                                }
                                FallbackCodec::Av1 => {
                                    Self::software_fallback_av1(w, h, &extradata)?
                                }
                                FallbackCodec::Vp8 => {
                                    Self::software_fallback_vp8(w, h, &extradata)?
                                }
                                FallbackCodec::Vp9 => {
                                    Self::software_fallback_vp9(w, h, &extradata)?
                                }
                            };
                            self.inner = DecoderInner::Software(sw);
                            // Only forward the current packet if it's a keyframe.
                            // Inter frames right after fallback reference state HW
                            // never produced for SW, so they'd always error with
                            // "references empty ref_pic_list" and trigger a
                            // need_keyframe reset. Dropping them here lets the
                            // next keyframe start cleanly without spamming
                            // `videoson send after fallback` warnings.
                            if is_sync {
                                let packet = videoson::Packet {
                                    track_id: 0,
                                    pts: Some(pts_us),
                                    dts: None,
                                    duration: None,
                                    is_sync,
                                    data: data.to_vec(),
                                };
                                if let DecoderInner::Software(inner) = &mut self.inner {
                                    return inner.send_packet(&packet).map_err(|e| {
                                        anyhow::anyhow!("videoson send after fallback: {e:?}")
                                    });
                                }
                            }
                            return Ok(());
                        }
                    }
                }
                res.map_err(|e| anyhow::anyhow!("hw decode: {e:?}"))
            }
        }
    }

    fn plane_to_arc(
        data: &videoson::PlaneData,
        width: usize,
        height: usize,
        stride: usize,
        shift: u8,
    ) -> Arc<[u8]> {
        let size = width * height;
        let mut arc = Arc::new_uninit_slice(size);
        // Safety: freshly created Arc has refcount 1.
        let uninit = Arc::get_mut(&mut arc).unwrap();
        // Cast MaybeUninit<u8> → u8 (same layout) for direct writing.
        let dst: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(uninit.as_mut_ptr().cast(), size) };
        // Rows past a truncated plane's data stay zeroed (black) rather than
        // uninitialized, keeping assume_init sound on corrupt input.
        dst.fill(0);
        match data {
            videoson::PlaneData::U8(s) => {
                for row in 0..height {
                    let src_start = row * stride;
                    let dst_start = row * width;
                    let avail = width.min(s.len().saturating_sub(src_start));
                    if avail == 0 {
                        break;
                    }
                    dst[dst_start..dst_start + avail]
                        .copy_from_slice(&s[src_start..src_start + avail]);
                }
            }
            videoson::PlaneData::U16(s) => {
                for row in 0..height {
                    let src_start = row * stride;
                    let dst_start = row * width;
                    for col in 0..width {
                        if src_start + col >= s.len() {
                            break;
                        }
                        dst[dst_start + col] = (s[src_start + col] >> shift) as u8;
                    }
                }
            }
        }
        // Safety: dst was zero-filled above, so every element is initialized.
        unsafe { arc.assume_init() }
    }

    /// Interleaved U/V at the NV12 chroma grid (`ceil(w/2) x ceil(h/2)` from a
    /// planar 4:2:0 / 4:2:2 / 4:4:4 frame.
    ///
    /// 4:2:0 is copied tap-for-tap, 4:2:2 averages each row pair and 4:4:4 each
    /// 2x2 block, so every planar layout lands on the half-resolution grid the
    /// renderer samples. Reads clamp to the stored stride and rows, so a short
    /// or padded plane degrades to edge replication instead of reading past it.
    /// Above 8 bits the samples are shifted down by the stream's depth.
    fn planar_uv_to_nv12(frame: &videoson::VideoFrame) -> Arc<[u8]> {
        let cw = (frame.width as usize).div_ceil(2);
        let ch = (frame.height as usize).div_ceil(2);
        let (taps_x, taps_y) = match frame.planes {
            videoson::VideoFramePlanes::Yuv422 => (1usize, 2usize),
            videoson::VideoFramePlanes::Yuv444 => (2, 2),
            _ => (1, 1),
        };
        let shift = frame.bit_depth.saturating_sub(8);

        let read = |plane: &videoson::VideoPlane, x: usize, y: usize| -> u32 {
            let stride = plane.stride.max(1);
            let x = x.min(stride - 1);
            match &plane.data {
                videoson::PlaneData::U8(s) => {
                    let y = y.min((s.len() / stride).saturating_sub(1));
                    s.get(y * stride + x).copied().unwrap_or(0) as u32
                }
                videoson::PlaneData::U16(s) => {
                    let y = y.min((s.len() / stride).saturating_sub(1));
                    (s.get(y * stride + x).copied().unwrap_or(0) as u32) >> shift
                }
            }
        };

        let u = &frame.plane_data[1];
        let v = &frame.plane_data[2];
        let taps = (taps_x * taps_y) as u32;
        let mut uv = Vec::with_capacity(cw * ch * 2);
        for cy in 0..ch {
            for cx in 0..cw {
                let mut u_sum = 0u32;
                let mut v_sum = 0u32;
                for dy in 0..taps_y {
                    for dx in 0..taps_x {
                        let x = cx * taps_x + dx;
                        let y = cy * taps_y + dy;
                        u_sum += read(u, x, y);
                        v_sum += read(v, x, y);
                    }
                }
                uv.push((u_sum / taps).min(255) as u8);
                uv.push((v_sum / taps).min(255) as u8);
            }
        }
        Arc::from(uv)
    }

    pub fn fallback_to_software(&mut self, _reason: &str) -> bool {
        #[cfg(feature = "hw")]
        if let Some((codec, w, h, extradata)) = self.fallback.take() {
            // Append the codec's own message when it produced one: a silent
            // MediaCodec stall gives no detail, a reporting one gives the
            // exact reason the backend died.
            let detail = match self.hw_output_error() {
                Some(be) => format!("{_reason}; decoder reported: {be}"),
                None => _reason.to_string(),
            };
            log::warn!("HW drain failed ({detail}), falling back to SW");
            let sw: Result<Box<dyn VideoDecoderTrait>, anyhow::Error> = match codec {
                FallbackCodec::H264 => Self::software_fallback_h264(w, h, &extradata),
                FallbackCodec::H265 => Self::software_fallback_hevc(w, h, &extradata),
                FallbackCodec::Av1 => Self::software_fallback_av1(w, h, &extradata),
                FallbackCodec::Vp8 => Self::software_fallback_vp8(w, h, &extradata),
                FallbackCodec::Vp9 => Self::software_fallback_vp9(w, h, &extradata),
            };
            match sw {
                Ok(dec) => {
                    self.inner = DecoderInner::Software(dec);
                    self.reorder.clear();
                    self.fallback_reason = Some(detail);
                    return true;
                }
                Err(e) => {
                    log::error!("fallback SW creation failed: {e:?}");
                    self.fallback_reason =
                        Some(format!("{detail}; software fallback unavailable: {e:?}"));
                }
            }
        }
        false
    }

    /// The hardware backend's own error message, if it reported one.
    fn hw_output_error(&self) -> Option<String> {
        #[cfg(feature = "hw")]
        {
            if let DecoderInner::Hardware(hw) = &self.inner {
                return hw.output_error().map(str::to_string);
            }
        }
        None
    }

    /// Exact reason the hardware backend was dropped, for surfacing to the user.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    pub fn drain_frames(
        &mut self,
        fallback_pts: Duration,
        load_serial: u64,
    ) -> Vec<DecodedVideoFrame> {
        // HW path: poll try_frame
        let color_info = self.color_info;
        match &mut self.inner {
            #[cfg(feature = "hw")]
            DecoderInner::Hardware(hw) => {
                match hw.try_drain_hw_frames() {
                    Ok(frames) => {
                        let mut saw_hw_decode_failure = false;
                        for frame in frames {
                            if let Some(decoded) =
                                hw_frame_to_decoded(frame, fallback_pts, load_serial, color_info)
                            {
                                self.reorder.push(decoded);
                            } else {
                                // hw_frame_to_decoded returns None on ensure_cpu / format errors
                                // (e.g. tiled DMABuf on VAAPI). Treat as HW failure.
                                saw_hw_decode_failure = true;
                            }
                        }
                        if saw_hw_decode_failure && self.fallback.is_some() {
                            let _ = self.fallback_to_software(
                                "hardware frame conversion failed (unsupported pixel layout)",
                            );
                        }
                    }
                    Err(e) => {
                        if hw_error_is_fatal(&e) {
                            let msg = format!("hardware output error: {e:?}");
                            self.fallback_to_software(&msg);
                        } else {
                            log::warn!("hw drain error: {e:?}");
                        }
                    }
                }
            }
            DecoderInner::Software(inner) => {
                let mut received = 0u32;
                let mut skipped = 0u32;
                while let Ok(Some(frame)) = inner.receive_frame() {
                    let w = frame.width as usize;
                    let h = frame.height as usize;
                    let uv_w = ((frame.width + 1) / 2 * 2) as usize;
                    let uv_h = ((frame.height + 1) / 2) as usize;
                    let depth_shift = frame.bit_depth.saturating_sub(8);

                    let uv_plane = match frame.planes {
                        // NV12 hands the interleaved plane over directly.
                        videoson::VideoFramePlanes::Nv12 => {
                            if frame.plane_data.len() < 2 {
                                skipped += 1;
                                continue;
                            }
                            Self::plane_to_arc(
                                &frame.plane_data[1].data,
                                uv_w,
                                uv_h,
                                frame.plane_data[1].stride,
                                depth_shift,
                            )
                        }
                        // Planar 4:2:0 / 4:2:2 / 4:4:4 at any depth: interleave
                        // U/V, resampled onto the NV12 chroma grid.
                        videoson::VideoFramePlanes::Yuv420
                        | videoson::VideoFramePlanes::Yuv422
                        | videoson::VideoFramePlanes::Yuv444 => {
                            if frame.plane_data.len() < 3 {
                                skipped += 1;
                                continue;
                            }
                            Self::planar_uv_to_nv12(&frame)
                        }
                        // Monochrome and anything newer has no interleaved
                        // chroma plane to feed the renderer.
                        _ => {
                            skipped += 1;
                            continue;
                        }
                    };

                    let y_plane = Self::plane_to_arc(
                        &frame.plane_data[0].data,
                        w,
                        h,
                        frame.plane_data[0].stride,
                        depth_shift,
                    );

                    let pts = frame
                        .pts
                        .map(|p| Duration::from_micros(p.max(0) as u64))
                        .unwrap_or(fallback_pts);

                    self.reorder.push(DecodedVideoFrame {
                        width: frame.width,
                        height: frame.height,
                        y_plane,
                        uv_plane,
                        pts,
                        load_serial,
                        color_info: videoson_color_info(frame.color_info).unwrap_or(color_info),
                        poc: frame.poc,
                    });
                    received += 1;
                }
                if received + skipped > 0 {
                    log::debug!(
                        "sw drain: received={} skipped_short={} reorder={}",
                        received,
                        skipped,
                        self.reorder.len()
                    );
                }
            }
        }

        if self.reorder.is_empty() {
            return Vec::new();
        }

        // Decoders emit in decode order, so an H.264 stream with B-pictures
        // hands back a picture only after the ones that follow it in display
        // order. Sorting the batch that just arrived cannot repair that: the
        // batch holds one packet's worth of pictures, and the reordering
        // crosses packet boundaries. Holding back `reorder_depth` pictures is
        // what makes the earliest-PTS frame provably final — with at most that
        // many pictures able to overtake it, anything older cannot still
        // arrive. The renderer's own PTS sort then only has to absorb jitter.
        self.reorder.sort_by_key(|f| f.pts);
        let mut out = Vec::new();
        while self.reorder.len() > self.reorder_depth {
            out.push(self.reorder.remove(0));
        }
        out
    }

    pub fn finish(&mut self) -> Result<Vec<DecodedVideoFrame>> {
        match &mut self.inner {
            DecoderInner::Software(inner) => {
                inner
                    .send_eos()
                    .map_err(|e| anyhow::anyhow!("videoson eos: {e:?}"))?;
            }
            #[cfg(feature = "hw")]
            DecoderInner::Hardware(hw) => {
                hw.flush()?;
            }
        }
        // Flush the reorder hold-back, which `drain_frames` never releases itself.
        let mut result = self.drain_frames(Duration::ZERO, 0);
        result.extend(self.reorder.drain(..));
        Ok(result)
    }

    pub fn reset(&mut self) {
        match &mut self.inner {
            DecoderInner::Software(inner) => {
                let _ = inner.reset();
            }
            #[cfg(feature = "hw")]
            DecoderInner::Hardware(hw) => {
                hw.reset();
            }
        }
        self.reorder.clear();
    }
}

pub use rediakit_bitstream::{
    avcc_to_annexb as avcc_to_annexb_with_len, nal_length_size_avcc as parse_nal_length_size,
    nal_length_size_hvcc as parse_nal_length_size_hevc, parse_avcc, parse_hvcc,
};

pub fn yuv420_uv_to_nv12(u_plane: &[u8], v_plane: &[u8], width: u32, height: u32) -> Vec<u8> {
    let uv_size = (width.div_ceil(2) * height.div_ceil(2)) as usize;
    let mut uv = Vec::with_capacity(uv_size * 2);
    for i in 0..uv_size {
        uv.push(u_plane.get(i).copied().unwrap_or(128));
        uv.push(v_plane.get(i).copied().unwrap_or(128));
    }
    uv
}

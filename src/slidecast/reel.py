"""The orchestrator: a list of slides (and recorded clips) in, one narrated MP4 out.

A :class:`Reel` ties the three pluggable pieces together — a renderer (HTML ->
PNG), a TTS provider (text -> audio + duration), and the ffmpeg steps (segment +
concat). Per slide it screenshots the HTML, narrates the text, and builds a
segment whose length fits the speech. A clip plays through instead, holding its
last frame if the speech runs longer. Then every segment is concatenated, and
any music bed, intro/outro sting or loudness target is mixed in. A bed or sting
given as "compose" is synthesized (:mod:`slidecast.sound`) into the work directory.
"""

from __future__ import annotations

import contextlib
import math
import shutil
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import cache as _cache
from . import check as _check
from . import qr as _qr
from . import sound as _sound
from . import typeset as _typeset
from . import video as _video
from .cache import Cache
from .ffmpeg import find_ffmpeg
from .models import Animation, Clip, Music, Segment, Slide, Sting, Theme
from .render import PlaywrightRenderer, Renderer
from .tts import SilentTTS, TTSProvider

# Seconds of quiet between the last word and the outro sting.
OUTRO_GAP = 0.3


def _on_frames(seconds: float, fps: int) -> float:
    """``seconds`` rounded up to a whole number of frames. A segment's picture can only be whole frames while its
    sound is exact, so a segment of any other length leaves the two a fraction of a frame apart, and the concat adds
    that up over a long reel (the voice ahead of or behind its slides by seconds)."""
    return math.ceil(seconds * fps - 1e-6) / fps


class ReelCheckError(ValueError):
    """The rendered reel failed its end checks (black at the end, or a long silent opening)."""


_TAGLINE_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
  html, body {{ margin: 0; width: 100%; height: 100%; }}
  body {{ background: {bg}; display: flex; align-items: center; justify-content: center; text-align: center; }}
  h1 {{ margin: 0; padding: 0 8%; font: 800 76px/1.2 -apple-system, system-ui, sans-serif; letter-spacing: -0.02em;
        {accent} }}
</style></head><body><h1>{text}</h1></body></html>"""


# Called as on_progress(index, total, segment) before each segment is built.
ProgressHook = Callable[[int, int, Segment], None]


@dataclass
class Reel:
    """A narrated slide reel.

    Args:
        width / height: Output resolution in pixels.
        fps: Output frame rate.
        tts: A text-to-speech provider. Defaults to silent (:class:`SilentTTS`),
            so a reel renders end to end with no audio backend configured.
        renderer: An HTML screenshotter. Defaults to :class:`PlaywrightRenderer`.
        silent_slide_seconds: Hold time for a slide with empty narration when it
            sets no ``min_duration`` of its own.
        music: An optional bed under the whole reel — a :class:`Music`, or a
            path for its defaults (low, faded, ducked under the voice). "compose"
            synthesizes one that outlasts the reel (needs numpy).
        intro / outro: Optional :class:`Sting` cues (or paths). The intro plays
            from t=0; the outro ends with the reel. "compose" synthesizes the
            stock intro or outro.
        lead_in: Seconds the first slide holds silent before its narration
            starts. None means the intro's length (0 with no intro), so the voice
            never talks over the intro.
        loudness: Integrated-loudness target for the final audio in LUFS (e.g.
            -16 for web). None leaves the level alone.
        theme: A :class:`Theme` for the cards the reel writes (the tagline and the closing card).
        close_on_title: With a :meth:`title_card`, end the reel on a reprise of it (with the tagline under it, if
            :meth:`tagline` was called) instead of on the last slide. False opts out.
        closing_seconds: How long that closing card holds, silent.
        closing_qr / closing_qr_label: A URL to show as a QR code on the closing card (bottom-right, on a white
            tile so phones scan it), with a short label under it.
        video_crf: A constant-quality setting (x264 CRF, lower is sharper; 16 to 18 for text-heavy slides) for the
            segments, with the slow preset and a keyframe every 2 s. None (the default) keeps the encoder's own
            defaults, which are far too soft for fine text at 1080p.
        scale: Pixel density of the output: the slides are laid out at ``width`` x ``height`` and the file is
            ``width * scale`` x ``height * scale``. A renderer set to the same device scale factor (a
            :class:`PlaywrightRenderer` made with ``device_scale_factor=scale``; the default one is) draws real detail
            at the larger size, so a 4K upload of a 1080p design has crisp text, not an enlarged 1080p frame.
            Clips are scaled to fit. 1 (the default) is the plain size.
    """

    width: int = 1920
    height: int = 1080
    fps: int = 25
    tts: TTSProvider = field(default_factory=SilentTTS)
    renderer: Renderer | None = None
    silent_slide_seconds: float = 3.0
    music: Music | str | Path | None = None
    intro: Sting | str | Path | None = None
    outro: Sting | str | Path | None = None
    lead_in: float | None = None
    loudness: float | None = None
    slides: list[Segment] = field(default_factory=list)
    theme: Theme = field(default_factory=Theme)
    close_on_title: bool = True
    closing_seconds: float = 4.0
    closing_qr: str | None = None
    closing_qr_label: str = ""
    video_crf: int | None = None
    scale: int = 1
    _title: str | None = field(default=None, init=False, repr=False)
    _tagline: str | None = field(default=None, init=False, repr=False)

    def add(self, html: str, narration: str = "", *,
            tail_pad: float = 0.0, min_duration: float = 0.0) -> Slide:
        """Append a slide and return it (chainable-ish convenience over the list)."""
        slide = Slide(html=html, narration=narration,
                      tail_pad=tail_pad, min_duration=min_duration)
        self.slides.append(slide)
        return slide

    def add_clip(self, video, narration: str = "", *,
                 tail_pad: float = 0.0, min_duration: float = 0.0) -> Clip:
        """Append a recorded clip (e.g. a screencast) narrated like a slide."""
        clip = Clip(video=video, narration=narration,
                    tail_pad=tail_pad, min_duration=min_duration)
        self.slides.append(clip)
        return clip

    def add_animated(self, html: str, narration: str = "", *, seconds: float,
                     tail_pad: float = 0.0, min_duration: float = 0.0) -> Animation:
        """Append an HTML page whose CSS animations play for ``seconds``, narrated like a clip.

        The animations are stepped frame by frame at the reel's fps, so the result is deterministic. The last
        frame holds if the narration runs longer than ``seconds``.
        """
        animation = Animation(html=html, narration=narration, seconds=seconds,
                              tail_pad=tail_pad, min_duration=min_duration)
        self.slides.append(animation)
        return animation

    def title_card(self, html: str, seconds: float = 3.0) -> Slide:
        """Open the reel with a silent title card for about ``seconds``, before the story starts.

        Call it first. The card is reprised at the end (see ``close_on_title``), so the reel never ends on black.
        """
        if self.slides:
            raise ValueError("title_card must be the first slide")
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        html = _typeset.sentences_on_lines(html)  # a sentence of the subtitle never wraps onto a line of its own
        self._title = html
        return self.add(html, min_duration=seconds)

    def tagline(self, text: str, *, tail_pad: float = 0.4) -> Slide:
        """The turn from problem to solution: ``text`` is spoken and shown big, in the theme's accent gradient.

        It is shown again under the title on the closing card.
        """
        if not text.strip():
            raise ValueError("tagline text must be non-empty")
        self._tagline = text
        html = _TAGLINE_HTML.format(text=_typeset.block_sentences(text), bg=self.theme.background,
                                    accent=self.theme.accent_css())
        return self.add(html, text, tail_pad=tail_pad)

    def problem(self, html: str, narration: str = "", *, seconds: float, tail_pad: float = 0.4) -> Animation:
        """Show the problem before the solution: an animated scene (see :meth:`add_animated`) that runs ahead of the
        payoff. Follow it with :meth:`tagline`, then the walkthrough."""
        return self.add_animated(html, narration, seconds=seconds, tail_pad=tail_pad)

    def _closing_slide(self) -> Slide | None:
        """The title card again, with the tagline under it, or None when the reel doesn't close on it."""
        if self._title is None or not self.close_on_title:
            return None
        html = self._title
        if self._tagline:
            tag = (f'<p class="tagline" style="position:relative;margin:30px 0 0;font:700 40px/1.3 system-ui,'
                   f'sans-serif;text-align:center;{self.theme.accent_css()}">'
                   f'{_typeset.block_sentences(self._tagline)}</p>')
            html = html.replace("</body>", tag + "</body>", 1) if "</body>" in html else html + tag
        if self.closing_qr:
            tile = _qr.qr_tile(self.closing_qr, self.closing_qr_label, body_color=self.theme.body_color)
            html = html.replace("</body>", tile + "</body>", 1) if "</body>" in html else html + tile
        return Slide(html=html, min_duration=self.closing_seconds)

    def _warn_lone_words(self, renderer, html: str, index: int) -> None:
        """Warn about each text block of slide ``index`` whose last line is one word (renderers that can measure)."""
        if not hasattr(renderer, "lone_words"):
            return
        for text in renderer.lone_words(_typeset.polish(html), width=self.width, height=self.height):
            warnings.warn(f"slide {index + 1}: last line is a single word: {text[:60]!r}", stacklevel=2)

    def _animation_clip(self, animation: Animation, renderer, work: Path, index: int, ffmpeg: str) -> Clip:
        """Render ``animation`` to a silent clip in ``work`` and return it as a :class:`Clip`."""
        if not hasattr(renderer, "animate"):
            raise TypeError(f"{type(renderer).__name__} can't render animations: it needs an animate() method "
                            "(PlaywrightRenderer has one)")
        frames = work / f"a{index:03d}_frames"
        renderer.animate(_typeset.polish(animation.html), frames, width=self.width, height=self.height,
                         fps=self.fps, seconds=animation.seconds)
        video = work / f"a{index:03d}.mp4"
        _video.encode_frames(frames, video, fps=self.fps, ffmpeg=ffmpeg)
        shutil.rmtree(frames, ignore_errors=True)
        return Clip(video=video, narration=animation.narration,
                    tail_pad=animation.tail_pad, min_duration=animation.min_duration)

    def _speak(self, text: str, audio: Path, cache: Cache | None) -> float | None:
        """Narrate ``text`` into ``audio`` (from the cache when this voice has said it before); return its length."""
        if cache is None:
            return self.tts.synthesize(text, audio)
        # "2": entries written before 12/9/2026 may hold another line's audio (see the unlink in render).
        key = _cache.digest("narration2", _cache.tts_identity(self.tts), text)
        hit = cache.get_audio(key, audio)
        if hit:
            return hit[0]
        narrated = self.tts.synthesize(text, audio)
        cache.put_audio(key, audio, narrated)
        return narrated

    def _segment_duration(self, slide: Slide, audio: Path, cache: Cache | None = None) -> float | None:
        """Narrate ``slide`` into ``audio`` and return the segment's target length.

        Returns a concrete duration when it's known (so the segment is padded to
        fit), or None to let the audio drive the length (ffmpeg ``-shortest``).
        """
        if not slide.narration.strip():
            seconds = slide.min_duration or self.silent_slide_seconds
            SilentTTS(seconds=seconds).synthesize("", audio)
            return seconds

        narrated = self._speak(slide.narration, audio, cache)
        if narrated is None:
            # Provider couldn't measure (e.g. MP3) — audio drives the length.
            return None
        return max(narrated + slide.tail_pad, slide.min_duration)

    def _clip_duration(self, clip: Clip, audio: Path, ffmpeg: str, cache: Cache | None = None) -> tuple:
        """Narrate ``clip`` into ``audio``; return (segment length, last-frame hold)."""
        length = _video.probe_duration(clip.video, ffmpeg=ffmpeg)
        if clip.narration.strip():
            spoken = self._speak(clip.narration, audio, cache)
            if spoken is None:
                spoken = _video.probe_duration(audio, ffmpeg=ffmpeg)
            spoken += clip.tail_pad
        else:
            spoken = 0.0
            SilentTTS(seconds=max(length, clip.min_duration)).synthesize("", audio)
        duration = max(length, spoken, clip.min_duration)
        return duration, duration - length

    @staticmethod
    def _compose_sting(sting: Sting | None, path: Path, synth) -> Sting | None:
        """Synthesize a "compose" sting into ``path``; pass any other sting through."""
        if sting is None or not sting.composed:
            return sting
        _sound.write_wav(path, synth())
        return replace(sting, file=path)

    @staticmethod
    def _compose_bed(bed: Music, raw: Path, end_hold: float, work: Path, ffmpeg: str) -> Music:
        """Synthesize a bed that outlasts the reel, so its own closing fade never loops in."""
        length = _video.probe_duration(raw, ffmpeg=ffmpeg) + end_hold + 4.0
        path = work / "music_bed.wav"
        _sound.write_long_bed(path, length, style=bed.style)
        return replace(bed, file=path)

    @staticmethod
    def _note_speech(speech: list, slide, audio: Path, seg: Path, clock: float,
                     delay: float, duration: float | None, ffmpeg: str) -> float:
        """Add the segment's spoken span (reel time) to ``speech``; return the next segment's start."""
        if slide.narration.strip():
            start = clock + delay
            speech.append((start, start + _video.probe_duration(audio, ffmpeg=ffmpeg)))
        if duration is None:  # the audio drove its length
            duration = _video.probe_duration(seg, ffmpeg=ffmpeg)
        return clock + duration

    def render(
        self,
        out_path,
        *,
        make_poster: bool = False,
        workdir: Path | None = None,
        ffmpeg: str | None = None,
        on_progress: ProgressHook | None = None,
        music=None,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        end_hold: float = 0.0,
        music_volume: float | None = None,
        music_fade: float | None = None,
        cache=None,
        on_cached: ProgressHook | None = None,
        verify: bool | None = None,
        youtube: bool = False,
    ) -> Path:
        """Render the whole reel to ``out_path`` (an .mp4). Returns the path.

        If ``make_poster`` is set, also writes ``<stem>_poster.jpg`` next to it and embeds it as the MP4's cover art.
        If ``youtube`` is set, also writes ``<stem>-youtube.mp4``, a 2x copy for upload
        (see :func:`video.youtube_copy`).

        When any of ``fade_in`` / ``fade_out`` / ``end_hold`` is non-zero, the
        concatenated reel is run through :func:`video.master` for a finished cut —
        fade in/out and a frozen end-hold, with the reel's music, stings and
        loudness mixed in the same pass. With only music, stings or loudness set,
        :func:`video.mix_music` mixes them and copies the video stream. With none
        of these the reel is concatenated straight to ``out_path``.

        ``music`` overrides :attr:`music` for this render; ``music_volume`` /
        ``music_fade`` override the bed's volume and both its fades.

        Narration and segments are kept in a cache (see :mod:`slidecast.cache`), so a rebuild redoes only the
        slides that changed. ``cache`` is a directory for it, False to turn it off, or None for the default
        (``SLIDECAST_CACHE``, else ``~/.cache/slidecast``). ``on_cached`` is called like ``on_progress`` for each
        segment taken from the cache instead of built.

        A reel with a :meth:`title_card` ends on a reprise of it (``close_on_title``). ``verify`` runs
        :func:`slidecast.check.check_ends` on the result and raises :class:`ReelCheckError` if the last 0.5 s has
        black frames or the first card runs over 4 s before any narration. None (the default) verifies reels that
        have a title card; True or False forces it.
        """
        if not self.slides:
            raise ValueError("Reel has no slides or clips")
        if self.scale < 1:
            raise ValueError("scale must be at least 1")
        density = getattr(self.renderer, "device_scale_factor", self.scale)
        if density != self.scale:
            raise ValueError(f"the renderer draws at device scale factor {density} but the reel's scale is "
                             f"{self.scale}: the slides would be enlarged, not sharper")
        out_w, out_h = self.width * self.scale, self.height * self.scale  # the file's size
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg or find_ffmpeg()
        bed = Music.of(music if music is not None else self.music)
        if bed is not None and music_volume is not None:
            bed = replace(bed, volume=music_volume)
        if bed is not None and music_fade is not None:
            bed = replace(bed, fade_in=music_fade, fade_out=music_fade)
        intro, outro = Sting.of(self.intro), Sting.of(self.outro)
        if any(x is not None and x.composed for x in (bed, intro, outro)):
            _sound.require_numpy()  # fail now, not after every slide is built

        cache = Cache.of(cache)
        if cache is not None:
            cache.prune()  # first, so an oversized cache from earlier runs shrinks before this render adds to it
        keep_work = workdir is not None
        work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="slidecast_"))
        work.mkdir(parents=True, exist_ok=True)
        # A reel of clips alone never needs a browser.
        plan = list(self.slides)
        if closing := self._closing_slide():
            plan.append(closing)
        needs_browser = any(isinstance(s, (Slide, Animation)) for s in plan)
        renderer = ((self.renderer or PlaywrightRenderer(device_scale_factor=self.scale))
                    if needs_browser else contextlib.nullcontext())

        segments: list[Path] = []
        total = len(plan)
        # When each line is spoken, so a ducking bed can dip under exactly those.
        plan_duck = bed is not None and bed.duck
        speech: list[tuple] = []
        clock = 0.0
        try:
            style = bed.style if bed is not None else "calm"  # composed stings match the bed's style
            intro = self._compose_sting(intro, work / "intro_sting.wav", lambda: _sound.intro_sting(style=style))
            outro = self._compose_sting(outro, work / "outro_sting.wav", lambda: _sound.outro_sting(style=style))
            lead_in = self.lead_in
            if lead_in is None:
                lead_in = _video.probe_duration(intro.file, ffmpeg=ffmpeg) if intro else 0.0
            slides = list(plan)
            if outro is not None and slides[-1].narration.strip():
                # The outro ends with the reel, so hold the last slide long enough
                # for it to start after the last word rather than over it.
                ring = _video.probe_duration(outro.file, ffmpeg=ffmpeg) + OUTRO_GAP
                slides[-1] = replace(slides[-1], tail_pad=max(slides[-1].tail_pad, ring))
            with renderer as r:
                for i, slide in enumerate(slides, start=1):
                    if on_progress:
                        on_progress(i, total, slide)
                    audio = work / f"s{i:03d}.wav"
                    seg = work / f"s{i:03d}.mkv"  # PCM audio, so the concat can't drift (video.AAC_SUFFIXES)
                    # The last render's files here are hardlinks into the cache: writing over one in place would
                    # overwrite the cached narration or segment of whatever stood at this position then.
                    audio.unlink(missing_ok=True)
                    seg.unlink(missing_ok=True)
                    # The first segment holds silent through the lead-in (the intro).
                    delay = lead_in if i == 1 else 0.0
                    if isinstance(slide, Animation):
                        slide = self._animation_clip(slide, r, work, i, ffmpeg)
                    if isinstance(slide, Clip):
                        duration, hold = self._clip_duration(slide, audio, ffmpeg, cache)
                        whole = _on_frames(duration + delay, self.fps)
                        duration, hold = whole - delay, hold + whole - delay - duration
                        key = cache and _cache.digest(
                            "clip2", _cache.file_digest(Path(slide.video)), _cache.file_digest(audio),
                            out_w, out_h, self.fps, duration + delay, hold, delay,
                            _cache.encode_key(self.video_crf))
                        if key and cache.get_segment(key, seg):
                            if on_cached:
                                on_cached(i, total, slide)
                        else:
                            _video.build_clip_segment(
                                slide.video, audio, seg,
                                width=out_w, height=out_h, fps=self.fps,
                                duration=duration + delay, hold=hold, delay=delay,
                                crf=self.video_crf, ffmpeg=ffmpeg,
                            )
                            if key:
                                cache.put_segment(key, seg)
                        segments.append(seg)
                        if plan_duck:
                            clock = self._note_speech(speech, slide, audio, seg, clock,
                                                      delay, duration + delay, ffmpeg)
                        continue
                    png = work / f"s{i:03d}.png"
                    r.screenshot(_typeset.polish(slide.html), png, width=self.width, height=self.height)
                    self._warn_lone_words(r, slide.html, i)
                    duration = self._segment_duration(slide, audio, cache)
                    if duration is not None:
                        duration = _on_frames(duration + delay, self.fps)
                    key = cache and _cache.digest(
                        "slide2", _cache.file_digest(png), _cache.file_digest(audio),
                        out_w, out_h, self.fps, duration, delay, _cache.encode_key(self.video_crf))
                    if key and cache.get_segment(key, seg):
                        if on_cached:
                            on_cached(i, total, slide)
                    else:
                        _video.build_segment(
                            png, audio, seg,
                            width=out_w, height=out_h, fps=self.fps,
                            duration=duration, delay=delay, crf=self.video_crf, ffmpeg=ffmpeg,
                        )
                        if key:
                            cache.put_segment(key, seg)
                    segments.append(seg)
                    if plan_duck:
                        clock = self._note_speech(speech, slide, audio, seg, clock,
                                                  delay, duration, ffmpeg)
            need_master = fade_in > 0 or fade_out > 0 or end_hold > 0
            need_mix = bool(bed or intro or outro) or self.loudness is not None
            raw = work / "_concat.mp4"
            if need_master or need_mix:
                _video.concat(segments, raw, ffmpeg=ffmpeg)
                if bed is not None and bed.composed:
                    bed = self._compose_bed(bed, raw, end_hold, work, ffmpeg)
            if need_master:
                _video.master(
                    raw, out_path, music=bed, intro=intro, outro=outro,
                    fade_in=fade_in, fade_out=fade_out, end_hold=end_hold,
                    loudness=self.loudness, ffmpeg=ffmpeg,
                    speech=speech if plan_duck else None,
                )
            elif need_mix:
                _video.mix_music(
                    raw, out_path, bed, intro=intro, outro=outro,
                    loudness=self.loudness, ffmpeg=ffmpeg,
                    speech=speech if plan_duck else None,
                )
            else:
                _video.concat(segments, out_path, ffmpeg=ffmpeg)
            if verify if verify is not None else self._title is not None:
                problems = _check.check_ends(out_path, ffmpeg=ffmpeg)
                if problems:
                    raise ReelCheckError(f"{out_path}: " + "; ".join(problems))
            if make_poster:
                # Past an opt-in fade-in, or the poster is a dark frame.
                image = _video.poster(out_path, out_path.with_name(out_path.stem + "_poster.jpg"),
                                      at=fade_in + 0.2 if fade_in > 0 else 0.0, ffmpeg=ffmpeg)
                _video.embed_poster(out_path, image, ffmpeg=ffmpeg)  # the file's own thumbnail
            if youtube:
                _video.youtube_copy(out_path, ffmpeg=ffmpeg)
        finally:
            if cache is not None:
                cache.prune()
            if not keep_work:
                shutil.rmtree(work, ignore_errors=True)
        return out_path

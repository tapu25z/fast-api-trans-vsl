from __future__ import annotations

import csv
import hashlib
import subprocess
import uuid
from difflib import SequenceMatcher
from pathlib import Path

from app.ollama_normalizer import OllamaCloudError, normalized_key, ollama_normalizer


BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_FILE = BASE_DIR / "data" / "kaggle_metadata" / "labels.csv"
FULL_DATA_DIR = BASE_DIR / "data" / "kaggle_dataset" / "videos"
FRONTEND_DATA_DIR = BASE_DIR.parent / "AISC2026-SignMate_Frontend" / "public" / "videos" / "vsl"
GENERATED_DIR = BASE_DIR / "static" / "generated"


class DatasetUnavailable(RuntimeError):
    pass


class VideoAssemblyError(RuntimeError):
    pass


class UnknownLearningSign(ValueError):
    pass


def _tokens(value: str) -> set[str]:
    return {token for token in normalized_key(value).split() if len(token) > 1}


COMMON_ALIASES: dict[str, str] = {
    # Đại từ nhân xưng
    "tôi": "chúng tôi (đại từ)",
    "mình": "chúng tôi (đại từ)",
    "chúng tôi": "chúng tôi (đại từ)",
    "chúng ta": "chúng tôi (đại từ)",
    "họ": "họ (đại từ)",
    "các bạn": "các bạn (2 người)",
    # Từ ngữ giao tiếp thông dụng
    "xin chào": "chào",
    "cảm ơn": "lễ phép",
    "xe hơi": "ô tô",
}


class KaggleVSLDictionary:
    def __init__(self) -> None:
        self._labels: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._labels is not None:
            return self._labels
        labels: dict[str, dict] = {}
        with LABELS_FILE.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                label = row["LABEL"].strip()
                filename = row["VIDEO"].strip()
                key = normalized_key(label)
                entry = labels.setdefault(key, {"label": label, "videos": []})
                if filename and filename not in entry["videos"]:
                    entry["videos"].append(filename)
        for alias, target in COMMON_ALIASES.items():
            target_key = normalized_key(target)
            alias_key = normalized_key(alias)
            if target_key in labels and alias_key not in labels:
                labels[alias_key] = {
                    "label": alias,
                    "videos": list(labels[target_key]["videos"]),
                }
        self._labels = labels
        return labels

    def candidates(self, text: str, limit: int = 250) -> list[str]:
        labels = self._load()
        text_key = normalized_key(text)
        text_tokens = _tokens(text)
        scored = []
        for key, entry in labels.items():
            label_tokens = _tokens(key)
            overlap = len(text_tokens & label_tokens)
            exact_bonus = 3.0 if f" {key} " in f" {text_key} " else 0.0
            coverage = overlap / max(len(label_tokens), 1)
            fuzzy = SequenceMatcher(None, text_key, key).ratio()
            score = exact_bonus + coverage * 2 + fuzzy
            if exact_bonus or overlap or fuzzy >= 0.45:
                scored.append((score, len(key), entry["label"]))
        scored.sort(reverse=True)
        return [item[2] for item in scored[:limit]]

    def ordered_matches(self, text: str) -> list[tuple[str, bool]]:
        labels = self._load()
        words = normalized_key(text).split()
        phrases = {
            tuple(key.split()): entry["label"]
            for key, entry in labels.items()
            if key
        }
        max_length = max((len(phrase) for phrase in phrases), default=1)
        tokens: list[tuple[str, bool]] = []
        index = 0
        while index < len(words):
            found = None
            found_length = 0
            for length in range(min(max_length, len(words) - index), 0, -1):
                phrase = tuple(words[index : index + length])
                if phrase in phrases:
                    found = phrases[phrase]
                    found_length = length
                    break
            if found:
                tokens.append((found, True))
                index += found_length
            else:
                tokens.append((words[index], False))
                index += 1
        return tokens

    def longest_matches(self, text: str) -> tuple[list[str], list[str]]:
        ordered = self.ordered_matches(text)
        matched = [token_text for token_text, is_matched in ordered if is_matched]
        unknown = [token_text for token_text, is_matched in ordered if not is_matched]
        return matched, unknown

    def _choose_video(self, label: str) -> str:
        entry = self._load().get(normalized_key(label))
        if not entry:
            raise DatasetUnavailable(f"Không có nhãn trong dataset: {label}")
        return entry["videos"][0]

    def _materialize(self, filename: str) -> Path:
        video = FULL_DATA_DIR / filename
        if video.is_file() and video.stat().st_size > 0:
            return video
        frontend_video = FRONTEND_DATA_DIR / filename
        if frontend_video.is_file() and frontend_video.stat().st_size > 0:
            return frontend_video
        raise DatasetUnavailable(
            f"Thiếu {filename}; hãy tải dataset vào data/kaggle_dataset/videos"
        )

    def resolve(self, labels: list[str]) -> list[dict]:
        resolved = []
        for label in labels:
            filename = self._choose_video(label)
            resolved.append({"label": label, "filename": filename, "path": self._materialize(filename)})
        return resolved


def assemble_videos(clips: list[dict], cache_key: str) -> Path:
    if not clips:
        raise VideoAssemblyError("Không có video để ghép")
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    output = GENERATED_DIR / f"{cache_key}.mp4"
    if output.is_file() and output.stat().st_size > 0:
        return output
    # Publish only complete files: concurrent requests must not stream an MP4
    # while ffmpeg is still writing it.
    temporary_output = GENERATED_DIR / f"{cache_key}-{uuid.uuid4().hex}.tmp.mp4"
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise VideoAssemblyError("Thiếu imageio-ffmpeg") from exc

    command = [ffmpeg, "-y"]
    for clip in clips:
        command.extend(["-i", str(clip["path"])])
    filters = []
    streams = []
    for index in range(len(clips)):
        name = f"v{index}"
        filters.append(
            f"[{index}:v]scale=640:480:force_original_aspect_ratio=decrease,"
            f"pad=640:480:(ow-iw)/2:(oh-ih)/2:black,fps=25,"
            f"setsar=1,setpts=PTS-STARTPTS[{name}]"
        )
        streams.append(f"[{name}]")
    filters.append(f"{''.join(streams)}concat=n={len(clips)}:v=1:a=0[outv]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outv]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary_output),
        ]
    )
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=180)
        temporary_output.replace(output)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", b"")
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")[-1000:]
        raise VideoAssemblyError(f"Không ghép được video: {detail}") from exc
    except OSError as exc:
        raise VideoAssemblyError("Không thể lưu video đã tạo") from exc
    finally:
        temporary_output.unlink(missing_ok=True)
    return output


class TextToVSLVideoService:
    def __init__(self) -> None:
        self.dictionary = KaggleVSLDictionary()

    def translate_exact(self, text: str) -> dict:
        # Lessons must not substitute similar words or let an LLM rewrite a letter.
        # The dataset explicitly labels zero as "0 (số không)".
        key = normalized_key(text)
        key = {"0": normalized_key("0 (số không)")}.get(key, key)
        try:
            entry = self.dictionary._load().get(key)
        except OSError as exc:
            raise DatasetUnavailable("Không đọc được từ điển video VSL") from exc
        if not entry:
            raise UnknownLearningSign("Chưa có video khớp chính xác với ký hiệu này")
        clips = self.dictionary.resolve([entry["label"]])
        digest = hashlib.sha256(clips[0]["filename"].encode("utf-8")).hexdigest()[:20]
        output = assemble_videos(clips, digest)
        return {
            "normalized_text": text,
            "labels": [entry["label"]],
            "unknown_words": [],
            "model": "dataset-exact",
            "clips": [{"label": entry["label"], "filename": clips[0]["filename"]}],
            "video_url": f"/static/generated/{output.name}",
        }

    def translate(self, text: str) -> dict:
        candidates = self.dictionary.candidates(text)
        try:
            normalized = ollama_normalizer.normalize(text, candidates)
        except OllamaCloudError:
            matched, unknown = self.dictionary.longest_matches(text)
            normalized = {
                "normalized_text": text,
                "units": matched,
                "unknown_words": unknown,
                "model": "longest-match-fallback",
            }
        if not normalized["units"]:
            fallback_units, fallback_unknown = self.dictionary.longest_matches(text)
            normalized["units"] = fallback_units
            normalized["unknown_words"] = list(
                dict.fromkeys([*normalized["unknown_words"], *fallback_unknown])
            )
        if not normalized["units"]:
            raise OllamaCloudError("AI không tìm được nhãn video phù hợp")
        if len(normalized["units"]) > 30:
            raise VideoAssemblyError("Tối đa 30 ký hiệu trong một lần ghép")
        clips = self.dictionary.resolve(normalized["units"])
        digest = hashlib.sha256(
            "\0".join(item["filename"] for item in clips).encode("utf-8")
        ).hexdigest()[:20]
        output = assemble_videos(clips, digest)
        labels = normalized.pop("units")
        return {
            **normalized,
            "labels": labels,
            "clips": [
                {"label": item["label"], "filename": item["filename"]} for item in clips
            ],
            "video_url": f"/static/generated/{output.name}",
        }


text_to_vsl_video_service = TextToVSLVideoService()

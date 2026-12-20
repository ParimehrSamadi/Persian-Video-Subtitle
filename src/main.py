
import whisper
import whisperx
import subprocess
import gc

from pathlib import Path


# ==========================================
# 1. Project paths and settings
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = BASE_DIR / "input" / "video1.mp4"
OUTPUT_DIR = BASE_DIR / "output"

SRT_PATH = OUTPUT_DIR / "subtitles.srt"
FINAL_VIDEO_PATH = OUTPUT_DIR / "final_video.mp4"

DEVICE = "cpu"

WHISPER_MODEL_NAME = "medium"

# Subtitle settings
MAX_CHARS = 84
MAX_LINE_CHARS = 42
MAX_DURATION = 4.5
MAX_GAP = 0.65


# ==========================================
# 2. Convert seconds to SRT timestamp
# ==========================================

def format_timestamp(seconds):

    milliseconds = round(seconds * 1000)

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    secs = milliseconds // 1000
    milliseconds %= 1000

    return (
        f"{hours:02}:"
        f"{minutes:02}:"
        f"{secs:02},"
        f"{milliseconds:03}"
    )


# ==========================================
# 3. Wrap subtitle text into lines
# ==========================================

def wrap_text(text, max_chars=MAX_LINE_CHARS):

    words = text.split()

    lines = []
    current_line = ""

    for word in words:

        candidate = f"{current_line} {word}".strip()

        if len(candidate) <= max_chars:

            current_line = candidate

        else:

            if current_line:
                lines.append(current_line)

            current_line = word

    if current_line:
        lines.append(current_line)

    return "\n".join(lines)


# ==========================================
# 4. Group aligned words into subtitle cues
# ==========================================

def create_subtitle_groups(word_segments):

    groups = []
    current_group = []

    for item in word_segments:

        word = item.get("word", "").strip()
        start = item.get("start")
        end = item.get("end")

        # Ignore words without valid timestamps
        if not word or start is None or end is None:
            continue

        if end <= start:
            continue

        if current_group:

            previous_end = current_group[-1]["end"]

            current_text = " ".join(
                w["word"] for w in current_group
            )

            candidate_text = f"{current_text} {word}".strip()

            current_start = current_group[0]["start"]

            gap = start - previous_end
            duration = end - current_start

            should_split = (
                len(candidate_text) > MAX_CHARS
                or gap > MAX_GAP
                or duration > MAX_DURATION
            )

            if should_split:

                groups.append(current_group)
                current_group = []

        current_group.append({
            "word": word,
            "start": start,
            "end": end
        })

    if current_group:
        groups.append(current_group)

    return groups


# ==========================================
# 5. Generate SRT file
# ==========================================

def create_srt(word_segments):

    groups = create_subtitle_groups(word_segments)

    if not groups:
        raise RuntimeError(
            "No valid aligned words were found."
        )

    with open(SRT_PATH, "w", encoding="utf-8-sig") as file:

        for index, group in enumerate(groups, start=1):

            text = " ".join(
                item["word"] for item in group
            )

            start = group[0]["start"]
            end = group[-1]["end"]

            formatted_text = wrap_text(text)

            file.write(f"{index}\n")
            file.write(
                f"{format_timestamp(start)} --> "
                f"{format_timestamp(end)}\n"
            )
            file.write(f"{formatted_text}\n\n")

    print(f"SRT created: {SRT_PATH}")
    print(f"Subtitle count: {len(groups)}")


# ==========================================
# 6. Transcribe audio with Whisper Medium
# ==========================================

def transcribe_video():

    print("\nLoading Whisper Medium...")

    model = whisper.load_model(
        WHISPER_MODEL_NAME,
        device=DEVICE
    )

    print("Transcribing Persian speech...")

    result = model.transcribe(
        str(VIDEO_PATH),
        language="fa",
        task="transcribe",
        fp16=False,
        beam_size=1
    )

    print("Transcription completed.")

    # Release Whisper model memory before alignment
    del model
    gc.collect()

    return result


# ==========================================
# 7. Align transcription with WhisperX
# ==========================================

def align_transcription(transcription):

    print("\nLoading audio...")

    audio = whisperx.load_audio(str(VIDEO_PATH))

    print("Loading Persian alignment model...")

    align_model, metadata = whisperx.load_align_model(
        language_code="fa",
        device=DEVICE
    )

    print("Aligning words with audio...")

    aligned_result = whisperx.align(
        transcription["segments"],
        align_model,
        metadata,
        audio,
        DEVICE,
        return_char_alignments=False
    )

    print("Alignment completed.")

    # Release alignment model memory
    del align_model
    gc.collect()

    return aligned_result


# ==========================================
# 8. Burn subtitles into video with FFmpeg
# ==========================================

def add_subtitles_to_video():

    print("\nCreating final video...")

    # Use relative path to avoid Windows drive-letter
    # escaping problems inside FFmpeg filter expressions.
    subtitle_relative_path = SRT_PATH.relative_to(
        BASE_DIR
    ).as_posix()

    subtitle_filter = (
        f"subtitles=filename='{subtitle_relative_path}':"
        "force_style='"
        "FontName=Arial,"
        "FontSize=22,"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "BorderStyle=1,"
        "Outline=2,"
        "Shadow=1,"
        "Alignment=2,"
        "MarginV=30"
        "'"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(VIDEO_PATH),
        "-vf",
        subtitle_filter,
        "-c:a",
        "copy",
        str(FINAL_VIDEO_PATH)
    ]

    subprocess.run(
        command,
        cwd=str(BASE_DIR),
        check=True
    )

    print("\nFinal video created!")
    print(f"Output: {FINAL_VIDEO_PATH}")


# ==========================================
# 9. Main pipeline
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not VIDEO_PATH.exists():

        print("Video file not found!")
        print(f"Expected location: {VIDEO_PATH}")
        return

    try:

        # Step 1: Speech recognition
        transcription = transcribe_video()

        # Step 2: Word-level alignment
        aligned_result = align_transcription(
            transcription
        )

        # Step 3: Generate subtitles
        word_segments = aligned_result.get(
            "word_segments",
            []
        )

        create_srt(word_segments)

        # Step 4: Burn subtitles into video
        add_subtitles_to_video()

        print("\nAll tasks completed successfully!")

    except subprocess.CalledProcessError as error:

        print("\nFFmpeg error:")
        print(error)

    except Exception as error:

        print("\nAn error occurred:")
        print(error)


if __name__ == "__main__":
    main()

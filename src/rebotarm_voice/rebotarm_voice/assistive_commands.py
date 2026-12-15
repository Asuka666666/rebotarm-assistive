"""English assistive voice command grammar for B601 DM cup-transfer tasks.

Pure Python, independent of ROS and audio backends. Designed for inclusive access:
supports both 1-2 word low-effort commands (e.g. 'drink', 'retract', 'left', 'stop')
and natural spoken phrases (e.g. 'please move left 10 centimeters', 'bring me water'),
while rejecting casual speech and negated utterances (except emergency stop).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


ENGLISH_INITIAL_PROMPT = (
    "Voice commands for an assistive robotic arm: "
    "stop halt freeze release unlock drink water bring cup to mouth "
    "retract done put back move to tray move to target go home reset "
    "move forward push away move back pull closer move left move right "
    "target forward target back target left target right "
    "slower faster closer to mouth further from mouth centimeters."
)

# Common Whisper ASR homophones / slips for short English robot commands.
WORD_CORRECTIONS = {
    "trey": "tray",
    "treys": "tray",
    "trays": "tray",
    "trade": "tray",
    "retrack": "retract",
    "retracted": "retract",
    "retracting": "retract",
    "retreat": "retract",
    "brake": "back",
    "mouths": "mouth",
    "mouse": "mouth",
    "sip": "drink",
    "drinking": "drink",
    "waters": "water",
    "homed": "home",
    "homing": "home",
    "unlocks": "unlock",
    "unlocked": "unlock",
    "released": "release",
    "stopped": "stop",
    "stopping": "stop",
    "halted": "halt",
    "centimetre": "cm",
    "centimetres": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "cms": "cm",
    "farther": "further",
}

NUMBER_WORDS = {
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}

# Safety stop always wins regardless of surrounding words or negation.
STOP_PATTERN = re.compile(
    r"\b(?:emergency\s+stop|stop(?:\s+now|\s+it|\s+moving|\s+please)?|halt|freeze|abort)\b"
)

# Casual questions or negations that should suppress non-stop actions.
BLOCKED_PATTERN = re.compile(
    r"\b(?:dont|do\s+not|not|never|cancel|no|nope|dont\s+want|what|why|how|when|where|maybe|wait|should\s+i)\b"
)

FILLER_PREFIX = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|robot|arm|assistant|please|can\s+you|could\s+you|would\s+you|"
    r"will\s+you|i\s+want\s+to|i\s+would\s+like\s+to|help\s+me|just|now|let\s+me)\s+)+"
)
FILLER_SUFFIX = re.compile(
    r"(?:\s+(?:please|now|thanks|thank\s+you|for\s+me|a\s+bit|a\s+little|bit|little))+$"
)


@dataclass(frozen=True)
class ParsedVoiceCommand:
    action: str
    label_zh: str
    distance_cm: float | None = None
    is_safety: bool = False


def normalize_english(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = cleaned.replace("'", "").replace("’", "")
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9.\s]", " ", cleaned)
    raw_tokens = [WORD_CORRECTIONS.get(tok, tok) for tok in cleaned.split()]
    # Collapse consecutive duplicate single words (e.g. Whisper stutter "unlock, unlock," -> "unlock").
    tokens: list[str] = []
    for tok in raw_tokens:
        if not tokens or tok != tokens[-1]:
            tokens.append(tok)
    # Collapse exact half-phrase repeats (e.g. "move left move left" -> "move left").
    if len(tokens) >= 4 and len(tokens) % 2 == 0:
        half = len(tokens) // 2
        if tokens[:half] == tokens[half:]:
            tokens = tokens[:half]
    return " ".join(tokens)


def _extract_distance_cm(text: str) -> tuple[str, float | None]:
    """Extract an optional 3..20 cm distance (digits or English number word)."""
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:cm)?\b", text)
    if m:
        val = float(m.group(1))
        if 3.0 <= val <= 20.0:
            stripped = (text[:m.start()] + " " + text[m.end():]).strip()
            return re.sub(r"\s+", " ", stripped), val
    for word, val in NUMBER_WORDS.items():
        m = re.search(rf"\b{word}\s*(?:cm)?\b", text)
        if m:
            stripped = (text[:m.start()] + " " + text[m.end():]).strip()
            return re.sub(r"\s+", " ", stripped), float(val)
    return text, None


def parse_assistive_command(text: str, *, wake_word: str = "") -> ParsedVoiceCommand | None:
    """Parse an English transcript into a bounded assistive robot action."""
    norm = normalize_english(text)
    if not norm:
        return None

    # 1. Emergency stop: highest priority, NEVER requires wake word, NEVER blocked.
    if STOP_PATTERN.search(norm):
        return ParsedVoiceCommand("safety_stop", "软件急停", is_safety=True)

    # Optional wake word for all non-stop actions.
    if wake_word:
        wake = normalize_english(wake_word)
        if wake and not norm.startswith(wake):
            return None
        norm = norm[len(wake):].strip()
        if not norm:
            return None

    # 2. Reject negated / interrogative / casual utterances.
    if BLOCKED_PATTERN.search(norm):
        return None

    # Strip polite filler prefixes/suffixes.
    core = FILLER_PREFIX.sub("", norm).strip()
    core = FILLER_SUFFIX.sub("", core).strip()
    core = re.sub(r"\b(?:by|about|around)\b", " ", core)
    core = re.sub(r"\s+", " ", core).strip()
    if not core:
        return None

    # 3. Release safety lock.
    if re.fullmatch(r"(?:release(?:\s+lock|\s+stop)?|unlock(?:\s+arm)?|resume|clear\s+stop)", core):
        return ParsedVoiceCommand("safety_release", "解除软件锁止", is_safety=True)

    # 4. Mouth safety distance tuning (check BEFORE general closer/further direction!).
    if re.fullmatch(r"(?:(?:move\s+)?(?:closer|nearer)\s+to\s+(?:the\s+)?mouth|decrease\s+(?:safety\s+)?distance)", core):
        return ParsedVoiceCommand("mouth_closer", "缩短近脸安全距 (-2 cm)")
    if re.fullmatch(r"(?:(?:move\s+)?further\s+from\s+(?:the\s+)?mouth|increase\s+(?:safety\s+)?distance)", core):
        return ParsedVoiceCommand("mouth_further", "增大近脸安全距 (+2 cm)")

    # 5. Speed tuning.
    if re.fullmatch(r"(?:slower|go\s+slower|move\s+slower|slow\s+down|decrease\s+speed)", core):
        return ParsedVoiceCommand("slower", "降低运动速度 (-20%)")
    if re.fullmatch(r"(?:faster|go\s+faster|move\s+faster|speed\s+up|increase\s+speed)", core):
        return ParsedVoiceCommand("faster", "提高运动速度 (+20%)")

    # 6. Core assistive tasks.
    if re.fullmatch(
        r"(?:drink(?:\s+water)?|water|mouth|to\s+(?:my\s+|the\s+)?mouth|"
        r"(?:bring|give|get|serve|move|take)\s+(?:me\s+)?(?:the\s+)?(?:cup|water)?\s*(?:to\s+(?:my\s+|the\s+)?mouth)?|"
        r"bring\s+(?:the\s+)?cup|bring\s+me\s+(?:the\s+)?(?:cup|water))",
        core,
    ):
        return ParsedVoiceCommand("serve_to_mouth", "送杯到嘴边")

    if re.fullmatch(
        r"(?:(?:im\s+done|i\s+am\s+done|all\s+done|done|finished)\s+)?"
        r"(?:retract(?:\s+(?:arm|cup))?|done|all\s+done|im\s+done|i\s+am\s+done|finished|finish|"
        r"put\s+(?:the\s+cup\s+|cup\s+|it\s+)?back|take\s+(?:the\s+cup\s+|cup\s+|it\s+)?away|"
        r"return\s+(?:the\s+)?cup|pull\s+back)",
        core,
    ):
        return ParsedVoiceCommand("retract_from_mouth", "安全缩回并放回原位")

    if re.fullmatch(
        r"(?:tray|to\s+(?:the\s+)?tray|on\s+(?:the\s+)?tray|"
        r"(?:move|put|place|set|bring)\s+(?:the\s+cup\s+|cup\s+|it\s+)?(?:to|on|onto|in|into)\s+(?:the\s+)?tray)",
        core,
    ):
        return ParsedVoiceCommand("move_to_tray", "夹杯到托盘")

    if re.fullmatch(
        r"(?:target|to\s+(?:the\s+)?(?:green\s+)?target|put\s+(?:it\s+|the\s+cup\s+)?there|"
        r"(?:move|put|place|set|bring)\s+(?:the\s+cup\s+|cup\s+|it\s+)?to\s+(?:the\s+)?(?:green\s+)?target)",
        core,
    ):
        return ParsedVoiceCommand("move_to_target", "移至绿点目标")

    if re.fullmatch(r"(?:home|go\s+home|return\s+home|reset(?:\s+arm)?|home\s+arm)", core):
        return ParsedVoiceCommand("home", "机械臂归位")

    # 7. Adjust green target point position (Perspective B) with optional distance (3..20 cm).
    dir_text, dist_cm = _extract_distance_cm(core)
    dist_tag = f" {dist_cm:.0f} cm" if dist_cm is not None else ""
    tgt_text = re.sub(r"\b(?:the|green|point|ring)\b", " ", dir_text)
    tgt_text = re.sub(r"\s+", " ", tgt_text).strip()
    m_tgt = re.fullmatch(r"(?:(?:move|shift|adjust|set)\s+)?target\s+(.+)", tgt_text)
    if m_tgt:
        sub = m_tgt.group(1).strip()
        if re.fullmatch(r"(?:(?:move|go|shift|push)\s+)?(?:forward|away|push\s+away|further)|push", sub):
            return ParsedVoiceCommand("target_forward", f"绿点目标向前移{dist_tag}", distance_cm=dist_cm)
        if re.fullmatch(r"(?:(?:move|go|shift|pull)\s+)?(?:back|backward|closer|pull\s+closer)|pull", sub):
            return ParsedVoiceCommand("target_backward", f"绿点目标向后移{dist_tag}", distance_cm=dist_cm)
        if re.fullmatch(r"(?:(?:move|go|shift)\s+)?left", sub):
            return ParsedVoiceCommand("target_left", f"绿点目标向左移{dist_tag}", distance_cm=dist_cm)
        if re.fullmatch(r"(?:(?:move|go|shift)\s+)?right", sub):
            return ParsedVoiceCommand("target_right", f"绿点目标向右移{dist_tag}", distance_cm=dist_cm)

    # 8. Directional relative cup shifts (Perspective B) with optional distance (3..20 cm).
    dir_text = re.sub(r"\b(?:the\s+cup|cup|it)\b", " ", dir_text)
    dir_text = re.sub(r"\s+", " ", dir_text).strip()

    if re.fullmatch(r"(?:(?:move|go|shift|push)\s+)?(?:forward|away|push\s+away|further)|push", dir_text):
        return ParsedVoiceCommand("move_forward", f"向前移动（推远）{dist_tag}", distance_cm=dist_cm)
    if re.fullmatch(r"(?:(?:move|go|shift|pull)\s+)?(?:back|backward|closer|pull\s+closer|come\s+closer)|pull", dir_text):
        return ParsedVoiceCommand("move_backward", f"向后移动（拉近）{dist_tag}", distance_cm=dist_cm)
    if re.fullmatch(r"(?:(?:move|go|shift|push|pull)\s+)?left", dir_text):
        return ParsedVoiceCommand("move_left", f"向左移动{dist_tag}", distance_cm=dist_cm)
    if re.fullmatch(r"(?:(?:move|go|shift|push|pull)\s+)?right", dir_text):
        return ParsedVoiceCommand("move_right", f"向右移动{dist_tag}", distance_cm=dist_cm)

    return None

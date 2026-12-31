"""Japanese phone classes and duration/loss priors used by the acoustic model."""

from __future__ import annotations


VOWELS = {"a", "i", "u", "e", "o"}
SYLLABIC_NASALS = {"N"}
STOPS = {"p", "b", "t", "d", "k", "g", "py", "by", "ty", "dy", "ky", "gy"}
AFFRICATES = {"ts", "ch", "j"}
FRICATIVES = {"f", "h", "hy", "s", "sh", "v", "z"}
NASALS = {"m", "my", "n", "ny"}
LIQUIDS = {"r", "ry"}
GLIDES = {"w", "y"}
SILENCES = {"", "<sil>", "sil", "sp", "pau", "SP"}

# At the acoustic model's 11.6 ms frame rate, notes up to ~140 ms often have
# only enough frames for an onset and a very short vowel. Keep the vowel as
# the stable part of the syllable; the preceding note still supplies VCV
# context through the continuous phone sequence.
SHORT_NOTE_MAX_FRAMES = 12
SHORT_NOTE_MIN_VOWEL_RATIO = 0.50

MIN_CONSONANT_FRAMES = {
    "stop": 2,
    "affricate": 3,
    "fricative": 4,
    "nasal": 2,
    "liquid": 2,
    "glide": 2,
    "other": 2,
}

CLASS_NAMES = (
    "silence",
    "vowel",
    "syllabic_nasal",
    "stop",
    "affricate",
    "fricative",
    "nasal",
    "liquid",
    "glide",
    "other",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


def phone_class(phone: str) -> str:
    if phone in SILENCES:
        return "silence"
    if phone in VOWELS:
        return "vowel"
    if phone in SYLLABIC_NASALS:
        return "syllabic_nasal"
    if phone in STOPS:
        return "stop"
    if phone in AFFRICATES:
        return "affricate"
    if phone in FRICATIVES:
        return "fricative"
    if phone in NASALS:
        return "nasal"
    if phone in LIQUIDS:
        return "liquid"
    if phone in GLIDES:
        return "glide"
    return "other"


def phone_class_id(phone: str) -> int:
    return CLASS_TO_ID[phone_class(phone)]


def duration_limit_ms(phone: str) -> float:
    return {
        "stop": 160.0,
        "affricate": 200.0,
        "fricative": 250.0,
        "nasal": 220.0,
        "liquid": 180.0,
        "glide": 180.0,
    }.get(phone_class(phone), 2000.0)


def is_unvoiced(phone: str) -> bool:
    return phone in {"p", "t", "k", "py", "ty", "ky", "ts", "ch", "f", "h", "hy", "s", "sh"}


def loss_weight(phone: str) -> float:
    return {
        "stop": 7.0,
        "affricate": 6.0,
        "fricative": 5.0,
        "nasal": 3.0,
        "liquid": 4.0,
        "glide": 3.0,
    }.get(phone_class(phone), 1.0)


def allocate_phone_frames(
    parts: list[str],
    frame_count: int,
    phone_durations_ms: dict[str, float],
    frame_ms: float = 512.0 / 44100.0 * 1000.0,
    phone_onset_ratios: dict[tuple[str, str], float] | None = None,
) -> list[int]:
    """Allocate a note's frames to phones without dropping its vowel.

    Consonants get their median aligned duration where the note permits it;
    the vowel uses the remaining frames. Every returned allocation is
    nonnegative and sums exactly to ``frame_count``.
    """
    if not parts:
        return []
    frame_count = max(0, int(frame_count))
    if len(parts) == 1:
        return [frame_count]
    if frame_count == 0:
        return [0] * len(parts)

    vowel_tokens = VOWELS | SYLLABIC_NASALS
    vowel_idx = next(
        (index for index in range(len(parts) - 1, -1, -1) if parts[index] in vowel_tokens),
        len(parts) - 1,
    )
    consonant_indices = [index for index in range(len(parts)) if index != vowel_idx]
    counts = [0] * len(parts)

    # Keep both a vowel and enough consonant frames to remain identifiable.
    # Short notes cannot satisfy every phone's preferred duration, so the
    # note-level vowel floor and class-specific consonant minimum share the
    # available frame budget.
    if frame_count <= SHORT_NOTE_MAX_FRAMES:
        vowel_floor = max(1, int(round(frame_count * SHORT_NOTE_MIN_VOWEL_RATIO)))
    else:
        vowel_floor = 1
    consonant_budget = min(frame_count - 1, frame_count - vowel_floor)
    if consonant_budget <= 0:
        counts[vowel_idx] = frame_count
        return counts

    # Prefer ratios measured from adjacent consonant-vowel intervals in the
    # singer's own TextGrids. This adapts each onset to its vowel and note
    # length instead of imposing one global consonant percentage.
    if phone_onset_ratios:
        vowel = parts[vowel_idx]
        onset_odds = []
        for index in consonant_indices:
            ratio = phone_onset_ratios.get((parts[index], vowel))
            if ratio is None:
                consonant_ms = float(phone_durations_ms.get(parts[index], 50.0))
                vowel_ms = float(phone_durations_ms.get(vowel, 450.0))
                ratio = consonant_ms / max(frame_ms, consonant_ms + vowel_ms)
            ratio = min(0.75, max(0.01, float(ratio)))
            onset_odds.append(ratio / (1.0 - ratio))
        onset_ratio = sum(onset_odds) / (1.0 + sum(onset_odds))
        ratio_budget = max(1, int(round(frame_count * onset_ratio)))
        minimum_budget = sum(
            MIN_CONSONANT_FRAMES.get(phone_class(parts[index]), 1)
            for index in consonant_indices
        )
        consonant_budget = min(
            consonant_budget,
            max(ratio_budget, minimum_budget),
        )
    else:
        minimum_budget = sum(
            MIN_CONSONANT_FRAMES.get(phone_class(parts[index]), 1)
            for index in consonant_indices
        )
        consonant_budget = min(
            frame_count - 1,
            frame_count - vowel_floor,
            max(consonant_budget, minimum_budget),
        )

    if len(consonant_indices) > consonant_budget:
        for index in consonant_indices[:consonant_budget]:
            counts[index] = 1
        counts[vowel_idx] = frame_count - consonant_budget
        return counts

    minimums = [
        MIN_CONSONANT_FRAMES.get(phone_class(parts[index]), 1)
        for index in consonant_indices
    ]
    if sum(minimums) > consonant_budget:
        allocations = [1] * len(consonant_indices)
        remaining = consonant_budget - len(allocations)
        while remaining > 0:
            candidates = [i for i, value in enumerate(allocations) if value < minimums[i]]
            if not candidates:
                break
            index = max(
                candidates,
                key=lambda i: (minimums[i] - allocations[i]) / minimums[i],
            )
            allocations[index] += 1
            remaining -= 1
        for index, allocation in zip(consonant_indices, allocations):
            counts[index] = allocation
        counts[vowel_idx] = frame_count - sum(counts)
        return counts

    desired = []
    for index in consonant_indices:
        duration = float(phone_durations_ms.get(parts[index], 50.0))
        duration = min(max(duration, frame_ms), 150.0)
        class_minimum = MIN_CONSONANT_FRAMES.get(phone_class(parts[index]), 1)
        desired.append(max(class_minimum, int(round(duration / frame_ms))))

    if sum(desired) <= consonant_budget:
        allocations = desired
    else:
        # Preserve each phone's articulatory minimum, then distribute the
        # remaining frames in proportion to its measured duration.
        extra_budget = consonant_budget - sum(minimums)
        extra_desired = [max(0, value - minimum) for value, minimum in zip(desired, minimums)]
        total_extra_desired = sum(extra_desired)
        if extra_budget > 0 and total_extra_desired > 0:
            exact = [value * extra_budget / total_extra_desired for value in extra_desired]
            extras = [int(value) for value in exact]
            remainder = extra_budget - sum(extras)
            for index in sorted(
                range(len(exact)),
                key=lambda i: exact[i] - extras[i],
                reverse=True,
            )[:remainder]:
                extras[index] += 1
        else:
            extras = [0] * len(minimums)
        allocations = [minimum + extra for minimum, extra in zip(minimums, extras)]

    for index, allocation in zip(consonant_indices, allocations):
        counts[index] = allocation
    counts[vowel_idx] = frame_count - sum(counts)
    return counts

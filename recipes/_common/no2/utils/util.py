from os.path import isdir, isfile, join
from typing import Literal, overload

import jaconv  # ty: ignore[import-not-found]  # optional dependency
import numpy as np
from nnmnkwii.io import hts


def merge_sil(lab: hts.HTSLabelFile) -> hts.HTSLabelFile:
    N = len(lab)
    f = hts.HTSLabelFile()
    f.append(lab[0], strict=False)
    is_full_context = "@" in lab[0][-1]
    for i in range(1, N):
        if (is_full_context and "-sil" in f[-1][-1] and "-sil" in lab[i][-1]) or (
            not is_full_context and f[-1][-1] == "sil" and lab[i][-1] == "sil"
        ):
            # extend sil
            f.end_times[-1] = lab[i][1]
        else:
            f.append(lab[i], strict=False)
    return f


def _is_silence(label: str) -> bool:
    is_full_context = "@" in label
    if is_full_context:
        is_silence = "-sil" in label or "-pau" in label
    else:
        is_silence = label == "sil" or label == "pau"
    return is_silence


@overload
def trim_long_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: Literal[False] = ..., threshold: float = ...
) -> hts.HTSLabelFile: ...
@overload
def trim_long_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: Literal[True], threshold: float = ...
) -> tuple[hts.HTSLabelFile, int, int]: ...
def trim_long_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: bool = False, threshold: float = 10.0
) -> hts.HTSLabelFile | tuple[hts.HTSLabelFile, int, int]:
    forward = 0
    while True:
        d = (lab.end_times[forward] - lab.start_times[forward]) * 1e-7
        if _is_silence(lab.contexts[forward]) and d > threshold:
            forward += 1
        else:
            break

    backward = len(lab) - 1
    while True:
        d = (lab.end_times[backward] - lab.start_times[backward]) * 1e-7
        if _is_silence(lab.contexts[backward]) and d > threshold:
            backward -= 1
        else:
            break

    if return_indices:
        return lab[forward : backward + 1], forward, backward
    else:
        return lab[forward : backward + 1]


def compute_nosil_duration(lab: hts.HTSLabelFile, threshold: float = 5.0) -> float:
    is_full_context = "@" in lab[0][-1]
    sum_d = 0
    for s, e, label in lab:
        d = (e - s) * 1e-7
        if is_full_context:
            is_silence = "-sil" in label or "-pau" in label
        else:
            is_silence = label == "sil" or label == "pau"
        if is_silence and d > threshold:
            pass
        else:
            sum_d += d
    return sum_d


def segment_labels(
    lab: hts.HTSLabelFile,
    strict: bool = True,
    threshold: float = 1.0,
    min_duration: float = 5.0,
    force_split_threshold: float = 10.0,
) -> tuple[list[hts.HTSLabelFile], list[int], list[int]]:
    """Segment labels based on sil/pau

    Example:
    [a b c sil d e f pau g h i sil j k l]
    ->
    [a b c] [d e f] [g h i] [j k l]

    """
    segments = []
    seg = hts.HTSLabelFile()
    start_indices = []
    end_indices = []
    si = 0
    large_silence_detected = False

    for idx, (s, e, label) in enumerate(lab):  # ty: ignore[invalid-argument-type]  # iterable via __getitem__
        d = (e - s) * 1e-7
        is_silence = _is_silence(label)

        # Compute duration except for long silences
        seg_d = compute_nosil_duration(seg) if len(seg) > 0 else 0

        # let's try to split
        # if we find large silence, force split regardless min_duration
        if (d > force_split_threshold) or (
            is_silence and d > threshold and seg_d > min_duration
        ):
            if idx == len(lab) - 1:
                continue
            elif len(seg) > 0:
                large_silence_detected = d > force_split_threshold
                start_indices.append(si)
                si = 0
                end_indices.append(idx - 1)
                segments.append(seg)
                seg = hts.HTSLabelFile()
            continue
        else:
            if len(seg) == 0:
                si = idx
            seg.append((s, e, label), strict)

    if len(seg) > 0:
        seg_d = compute_nosil_duration(seg)
        # If the last segment is short, combine with the previous segment.
        if seg_d < min_duration and not large_silence_detected:
            end_indices[-1] = si + len(seg) - 1
        else:
            start_indices.append(si)
            end_indices.append(si + len(seg) - 1)

    #  Trim large sil for each segment
    segments2 = []
    start_indices_new, end_indices_new = [], []
    for s, e in zip(start_indices, end_indices, strict=False):
        seg = lab[s : e + 1]

        # ignore "sil" or "pau" only segment
        if len(seg) == 1 and _is_silence(seg.contexts[0]):
            continue
        seg2, forward, backward = trim_long_sil_and_pau(seg, return_indices=True)

        start_indices_new.append(s + forward)
        end_indices_new.append(s + backward)

        segments2.append(seg2)

    return segments2, start_indices_new, end_indices_new


def prep_ph2num(dic_path: str) -> dict[str, int]:
    if isdir(dic_path):
        _dic_path = join(dic_path, "japanese.utf_8.table")
    elif isfile(dic_path):
        _dic_path = dic_path

    phone_mapping = {}

    with open(_dic_path, encoding="UTF-8") as f:
        for label in f:
            s = label.strip().split()
            key = jaconv.hira2kata(s[0])
            phone_mapping[key] = s[1:]
    ph2num = {}
    counter = 0
    for p in ["sil", "pau", "br"]:
        ph2num[p] = counter
        counter += 1
    for v in phone_mapping.values():
        for p in v:
            if p not in ph2num:
                ph2num[p] = counter
                counter += 1
    # undef
    ph2num["xx"] = counter

    return ph2num


def ph2numeric(contexts: list[str], ph2num: dict[str, int]) -> list[int]:
    return [ph2num[k] for k in contexts]


def fix_offset(lab: hts.HTSLabelFile) -> hts.HTSLabelFile:
    offset = lab.start_times[0]
    lab.start_times = np.asarray(lab.start_times) - offset
    lab.end_times = np.asarray(lab.end_times) - offset
    return lab


def score_shift_falls_back(lab: hts.HTSLabelFile, offset: int) -> bool:
    """Whether ``shift_score`` falls back to the score's own start (timelag is lost)."""
    return bool(lab.end_times[0] - offset <= 0)


def shift_score(lab: hts.HTSLabelFile, offset: int) -> hts.HTSLabelFile:
    """Shift a score label onto the audio timeline (audio starts at ``offset``).

    The first phoneme starts at 0. If it would end before the audio starts (a segment
    starting with a note slightly before the aligned one), fall back to its own start.
    """
    if score_shift_falls_back(lab, offset):
        offset = lab.start_times[0]
    lab.start_times = list(np.asarray(lab.start_times) - offset)
    lab.end_times = list(np.asarray(lab.end_times) - offset)
    lab.start_times[0] = 0
    return lab


@overload
def trim_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: Literal[False] = ...
) -> hts.HTSLabelFile: ...
@overload
def trim_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: Literal[True]
) -> tuple[hts.HTSLabelFile, int, int]: ...
def trim_sil_and_pau(
    lab: hts.HTSLabelFile, return_indices: bool = False
) -> hts.HTSLabelFile | tuple[hts.HTSLabelFile, int, int]:

    forward = 0
    while "-sil" in lab.contexts[forward] or "-pau" in lab.contexts[forward]:
        forward += 1

    backward = len(lab) - 1
    while "-sil" in lab.contexts[backward] or "-pau" in lab.contexts[backward]:
        backward -= 1

    if return_indices:
        return lab[forward : backward + 1], forward, backward
    else:
        return lab[forward : backward + 1]


def get_note_indices(lab: hts.HTSLabelFile) -> list[int]:
    note_indices = [0]
    last_start_time = lab.start_times[0]
    for idx in range(1, len(lab)):
        if lab.start_times[idx] != last_start_time:
            note_indices.append(idx)
            last_start_time = lab.start_times[idx]
        else:
            pass
    return note_indices


def fix_mono_lab_before_align(lab: hts.HTSLabelFile, spk: str) -> hts.HTSLabelFile:
    # There is nothing to do
    return lab


def fix_mono_lab_after_align(lab: hts.HTSLabelFile, spk: str) -> hts.HTSLabelFile:
    if spk == "natsumeyuuri":
        return _fix_mono_lab_after_align_natsume_singing(lab)
    else:
        return _fix_mono_lab_after_align_default(lab)


def _fix_mono_lab_after_align_natsume_singing(
    lab: hts.HTSLabelFile,
) -> hts.HTSLabelFile:
    f = hts.HTSLabelFile()
    f.append(lab[0])
    for i in range(1, len(lab)):
        # fix consecutive pau/sil
        if (f.contexts[-1] == "pau" or f.contexts[-1] == "sil") and (
            lab.contexts[i] == "pau" or lab.contexts[i] == "sil"
        ):
            print("Consecutive pau/sil-s are detected.")
            d = round((f.end_times[-1] - f.start_times[-1]) / 2)
            f.end_times[-1] = f.start_times[-1] + d
            f.append((f.end_times[-1], lab.end_times[i], lab.contexts[i]))
        elif (
            f.contexts[-1] == lab.contexts[i]
            and f.start_times[-1] == lab.start_times[i]
            and f.end_times[-1] == lab.end_times[i]
        ):
            # duplicated vowel before "cl"?
            print(
                f"{f.contexts[-1]} and {lab.contexts[i]} have the same start_time {f.start_times[-1]} and end_time {f.end_times[-1]}."
            )
            print("There seems to be a missing phoneme in mono_dtw.")
            d = round((lab.end_times[i] - lab.start_times[i]) / 2)
            f.end_times[-1] = f.start_times[-1] + d
            f.append((f.end_times[-1], lab.end_times[i], lab.contexts[i]))
        elif f.end_times[-1] != lab.start_times[i]:
            # There is a gap between the end_times of the last phoneme and
            # the start_times of the next phoneme
            print(
                "end_time {} of the phoneme {} and start_time {} of the phoneme {} is not the same.".format(  # noqa
                    f.end_times[-1], f.contexts[-1], lab.start_times[i], lab.contexts[i]
                )
            )
            print("There seems to be a missing phoneme in generated_mono_round.")
            # expand lab.start_times[i] to f.end_times[-1]
            f.append((f.end_times[-1], lab.end_times[i], lab.contexts[i]))
        else:
            f.append(lab[i], strict=False)
    return f


def _fix_mono_lab_after_align_default(lab: hts.HTSLabelFile) -> hts.HTSLabelFile:

    f = hts.HTSLabelFile()
    f.append(lab[0])
    for i in range(1, len(lab)):
        # fix consecutive pau/sil
        if (f.contexts[-1] == "pau" or f.contexts[-1] == "sil") and (
            lab.contexts[i] == "pau" or lab.contexts[i] == "sil"
        ):
            print("Consecutive pau/sil-s are detected.")
            d = round((f.end_times[-1] - f.start_times[-1]) / 2)
            f.end_times[-1] = f.start_times[-1] + d
            f.append((f.end_times[-1], lab.end_times[i], lab.contexts[i]))
        elif f.end_times[-1] != lab.start_times[i]:
            # There is a gap between the end_times of the last phoneme and
            # the start_times of the next phoneme
            print(
                "end_time {} of the phoneme {} and start_time {} of the phoneme {} is not the same.".format(  # noqa
                    f.end_times[-1], f.contexts[-1], lab.start_times[i], lab.contexts[i]
                )
            )
            print("There seems to be a missing phoneme in generated_mono_round.")
            # expand lab.start_times[i] to f.end_times[-1]
            f.append((f.end_times[-1], lab.end_times[i], lab.contexts[i]))
        else:
            f.append(lab[i], strict=False)
    return f

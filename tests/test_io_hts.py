from os.path import dirname, join

import numpy as np
import pytest
from nnmnkwii.io import hts

from nnsvs.io.hts import (
    _is_br,
    _is_silence,
    _label2phoneme_for_phrases,
    compute_nosil_duration,
    fix_label_offset_to_zero,
    full_to_mono,
    get_note_frame_indices,
    get_pitch_index,
    get_pitch_indices,
    merge_sil,
    overwrite_phoneme_flags_,
    segment_labels,
)

DATA_DIR = join(dirname(__file__), "data")
SEC = 10_000_000  # HTS label unit is 100 ns
SAMPLES = ["sample1", "sample2", "sample3", "meltdown_main", "sample4"]


def _full(ph: str) -> str:
    return f"v@xx^pau-{ph}+r=e_xx%xx^xx_xx~xx-1!1[xx$xx]xx/A:"


def _make_labels(
    spec: list[tuple[str, float]], full: bool = False, offset: float = 0.0
) -> hts.HTSLabelFile:
    """Make labels from (phoneme, duration in sec) pairs."""
    labels = hts.HTSLabelFile()
    t = int(offset * SEC)
    for ph, d in spec:
        e = t + int(d * SEC)
        labels.append((t, e, _full(ph) if full else ph), strict=False)
        t = e
    return labels


# --- pitch index ---------------------------------------------------------


def _expected_pitch_columns(
    binary_dict: dict, numeric_dict: dict
) -> tuple[list[int], int]:
    cols = [
        len(binary_dict) + i
        for i, (_, q) in numeric_dict.items()
        if q.pattern.startswith(("/D", "/E", "/F"))
    ]
    e_col = next(
        len(binary_dict) + i
        for i, (_, q) in numeric_dict.items()
        if q.pattern.startswith("/E")
    )
    return cols, e_col


@pytest.mark.parametrize("hed", ["test.hed", "jp_test.hed"])
def test_get_pitch_index_and_indices(hed: str) -> None:
    binary_dict, numeric_dict = hts.load_question_set(join(DATA_DIR, hed))
    cols, e_col = _expected_pitch_columns(binary_dict, numeric_dict)
    assert len(cols) >= 3

    # CQS d1/e1/f1 are the first three numeric features
    n = len(binary_dict)
    assert cols[:3] == [n, n + 1, n + 2]
    assert get_pitch_index(binary_dict, numeric_dict) == e_col == n + 1
    assert get_pitch_indices(binary_dict, numeric_dict)[:3] == [n, n + 1, n + 2]


@pytest.mark.parametrize("hed", ["test.hed", "jp_test.hed"])
def test_get_pitch_indices_only_contiguous_dfe(hed: str) -> None:
    binary_dict, numeric_dict = hts.load_question_set(join(DATA_DIR, hed))
    indices = get_pitch_indices(binary_dict, numeric_dict)
    n = len(binary_dict)
    # contiguous from the first numeric feature, each is a /D, /E or /F question
    assert indices == list(range(n, n + len(indices)))
    for i in indices:
        assert numeric_dict[i - n][1].pattern.startswith(("/D", "/E", "/F"))


@pytest.mark.parametrize("hed", ["test.hed", "jp_test.hed"])
def test_get_note_frame_indices(hed: str) -> None:
    binary_dict, numeric_dict = hts.load_question_set(join(DATA_DIR, hed))
    pitch_idx = get_pitch_index(binary_dict, numeric_dict)
    dim = len(binary_dict) + len(numeric_dict)
    in_feats = np.zeros((10, dim), dtype=np.float32)
    in_feats[[2, 3, 7], pitch_idx] = [60.0, 61.0, 0.5]
    # other columns must not affect the result
    in_feats[[0, 9], pitch_idx - 1] = 1.0
    in_feats[[1, 5], pitch_idx + 1] = 1.0
    np.testing.assert_array_equal(
        get_note_frame_indices(binary_dict, numeric_dict, in_feats), [2, 3, 7]
    )


def test_get_note_frame_indices_no_notes() -> None:
    binary_dict, numeric_dict = hts.load_question_set(join(DATA_DIR, "test.hed"))
    in_feats = np.zeros((5, len(binary_dict) + len(numeric_dict)))
    assert len(get_note_frame_indices(binary_dict, numeric_dict, in_feats)) == 0


# --- predicates ----------------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize(
    ("ph", "is_br", "is_silence"),
    [
        ("br", True, False),
        ("sil", False, True),
        ("pau", False, True),
        ("a", False, False),
        ("b", False, False),  # must not be confused with br
        ("cl", False, False),
    ],
)
def test_is_br_and_is_silence(
    ph: str, is_br: bool, is_silence: bool, full: bool
) -> None:
    label = _full(ph) if full else ph
    assert _is_br(label) is is_br
    assert _is_silence(label) is is_silence


# --- full_to_mono --------------------------------------------------------


def test_full_to_mono_returns_mono_as_is() -> None:
    mono = _make_labels([("sil", 1), ("a", 1)])
    assert full_to_mono(mono) is mono
    assert mono.contexts == ["sil", "a"]


def test_full_to_mono_converts_contexts_and_keeps_times() -> None:
    full = _make_labels([("sil", 1), ("a", 1), ("br", 1)], full=True)
    mono = full_to_mono(full)
    assert mono.contexts == ["sil", "a", "br"]
    assert mono.start_times == full.start_times
    assert mono.end_times == full.end_times
    # the input is not modified
    assert "@" in full.contexts[0]


# --- compute_nosil_duration ---------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_compute_nosil_duration(full: bool) -> None:
    labels = _make_labels(
        [("sil", 6), ("a", 1), ("pau", 2), ("b", 1), ("pau", 5), ("sil", 10)],
        full=full,
    )
    # sil 6 and sil 10 exceed 5.0 and are excluded; pau 2, pau 5 (== threshold) stay
    assert compute_nosil_duration(labels) == pytest.approx(1 + 2 + 1 + 5)
    assert compute_nosil_duration(labels, threshold=1.0) == pytest.approx(1 + 1)
    assert compute_nosil_duration(labels, threshold=100.0) == pytest.approx(25)


@pytest.mark.parametrize("full", [False, True])
def test_compute_nosil_duration_non_silence_is_always_counted(full: bool) -> None:
    labels = _make_labels([("a", 30), ("br", 20)], full=full)
    assert compute_nosil_duration(labels) == pytest.approx(50)


# --- merge_sil -----------------------------------------------------------


@pytest.mark.parametrize("full", [False, True])
def test_merge_sil_merges_consecutive_sil(full: bool) -> None:
    labels = _make_labels(
        [("sil", 1), ("sil", 2), ("sil", 3), ("a", 1), ("sil", 1), ("sil", 1)],
        full=full,
        offset=1,
    )
    merged = merge_sil(labels)
    ph = ["sil", "a", "sil"]
    if full:
        assert merged.contexts == [_full(p) for p in ph]
    else:
        assert merged.contexts == ph
    assert list(merged.start_times) == [1 * SEC, 7 * SEC, 8 * SEC]
    assert list(merged.end_times) == [7 * SEC, 8 * SEC, 10 * SEC]
    # the input is not modified
    assert len(labels) == 6


@pytest.mark.parametrize("full", [False, True])
def test_merge_sil_keeps_non_sil(full: bool) -> None:
    labels = _make_labels(
        [("sil", 1), ("a", 1), ("a", 1), ("pau", 1), ("pau", 1), ("br", 1)],
        full=full,
    )
    merged = merge_sil(labels)
    # consecutive non-sil (including pau) are never merged
    assert merged.contexts == labels.contexts
    assert list(merged.start_times) == list(labels.start_times)
    assert list(merged.end_times) == list(labels.end_times)


def test_merge_sil_single_label() -> None:
    labels = _make_labels([("sil", 1)])
    assert merge_sil(labels).contexts == ["sil"]


# --- fix_label_offset_to_zero -------------------------------------------


def test_fix_label_offset_to_zero() -> None:
    labels = _make_labels([("a", 1), ("b", 2)], offset=5)
    fixed = fix_label_offset_to_zero(labels)
    assert fixed.start_times[0] == 0
    assert list(fixed.start_times) == [0, 1 * SEC]
    assert list(fixed.end_times) == [1 * SEC, 3 * SEC]
    assert fixed.contexts == ["a", "b"]


def test_fix_label_offset_to_zero_noop() -> None:
    labels = _make_labels([("a", 1), ("b", 2)])
    fixed = fix_label_offset_to_zero(labels)
    assert list(fixed.start_times) == [0, 1 * SEC]
    assert list(fixed.end_times) == [1 * SEC, 3 * SEC]


# --- _label2phoneme_for_phrases -----------------------------------------


def test_label2phoneme_for_phrases() -> None:
    labels = _make_labels([("a", 1), ("b", 1), ("c", 1), ("d", 1)])
    assert _label2phoneme_for_phrases(labels, 2, 2) == "c"
    assert _label2phoneme_for_phrases(labels, 2, 2, [0, 2]) == "c"
    assert _label2phoneme_for_phrases(labels, 1, 4) == "b c d"
    assert _label2phoneme_for_phrases(labels, 0, 4, None) == "a b c d"


def test_label2phoneme_for_phrases_note_indices() -> None:
    labels = _make_labels([("a", 1), ("b", 1), ("c", 1), ("d", 1)])
    # "," is inserted before a note start except for the phrase head
    assert _label2phoneme_for_phrases(labels, 0, 4, [0, 2]) == "a b, c d"
    assert _label2phoneme_for_phrases(labels, 0, 4, [0, 1, 2, 3]) == "a, b, c, d"
    assert _label2phoneme_for_phrases(labels, 0, 4, [0]) == "a b c d"
    assert _label2phoneme_for_phrases(labels, 0, 4, []) == "a b c d"
    # a note index equal to s (head) or e (outside) never produces ","
    assert _label2phoneme_for_phrases(labels, 1, 3, [1, 3]) == "b c"
    # note index at phrase head is ignored, inner one is used
    assert _label2phoneme_for_phrases(labels, 1, 4, [1, 3]) == "b c, d"


# --- overwrite_phoneme_flags_ -------------------------------------------


def test_overwrite_phoneme_flags_two_flags_raises() -> None:
    labels = hts.HTSLabelFile()
    labels.append((0, 50000, "v@xx^pau-o+r=e_xx%xx^xx_xx~xx-1!1[xx$xx]xx/A:"))
    labels.append((50000, 90000, "v@xx^pau-o+r=e_xx%xx^xx_xx^yy_xx~xx-1!1[xx/A:"))
    with pytest.raises(RuntimeError):
        overwrite_phoneme_flags_(labels, "soft")


def test_overwrite_phoneme_flags_no_flag_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ctx = "sil"
    labels = hts.HTSLabelFile()
    labels.append((0, 50000, ctx))
    overwrite_phoneme_flags_(labels, "soft")
    assert labels.contexts == [ctx]
    assert "Warn" in capsys.readouterr().out


def test_overwrite_phoneme_flags_multiple_labels() -> None:
    labels = _make_labels([("a", 1), ("b", 1)], full=True)
    overwrite_phoneme_flags_(labels, "soft")
    assert all("^soft_" in c for c in labels.contexts)
    assert labels.contexts[1].startswith("v@xx^pau-b+r=e_xx%xx^soft_")


# --- segment_labels ------------------------------------------------------


def _assert_segments_cover(
    labels: hts.HTSLabelFile, segments: list[hts.HTSLabelFile]
) -> None:
    for seg in segments:
        assert seg.start_times[0] == 0
        # segment is contiguous
        np.testing.assert_array_equal(seg.start_times[1:], seg.end_times[:-1])
    # concatenation covers the original contexts exactly once and in order
    concat = [c for seg in segments for c in seg.contexts]
    assert concat == labels.contexts
    total = sum(seg.end_times[-1] for seg in segments)
    assert total == labels.end_times[-1] - labels.start_times[0]


def test_segment_labels_basic_split() -> None:
    labels = _make_labels(
        [("a", 3), ("b", 3), ("sil", 0.5), ("c", 3), ("d", 3), ("sil", 0.5), ("e", 1)],
        offset=10,
    )
    segments = segment_labels(labels)
    assert [s.contexts for s in segments] == [
        ["a", "b", "sil"],
        # the short last segment is merged into the previous one
        ["c", "d", "sil", "e"],
    ]
    _assert_segments_cover(labels, segments)


def test_segment_labels_offset_is_removed() -> None:
    labels = _make_labels(
        [("a", 3), ("b", 3), ("sil", 0.5), ("c", 3), ("d", 3)], offset=10
    )
    segments = segment_labels(labels)
    assert len(segments) == 2
    assert all(s.start_times[0] == 0 for s in segments)
    assert segments[1].end_times[-1] == 6 * SEC
    # the input labels keep their offset
    assert labels.start_times[0] == 10 * SEC


def test_segment_labels_short_silence_not_split() -> None:
    labels = _make_labels([("a", 3), ("b", 3), ("sil", 0.05), ("c", 3), ("d", 3)])
    segments = segment_labels(labels)
    assert len(segments) == 1
    _assert_segments_cover(labels, segments)


def test_segment_labels_min_duration_not_reached() -> None:
    # sil is long enough, but the preceding segment is shorter than min_duration
    labels = _make_labels([("a", 1), ("b", 1), ("sil", 0.5), ("c", 1), ("d", 1)])
    segments = segment_labels(labels)
    assert len(segments) == 1
    _assert_segments_cover(labels, segments)


def test_segment_labels_force_split_long_silence() -> None:
    labels = _make_labels(
        [
            ("a", 3),
            ("b", 3),
            ("sil", 6),
            ("c", 3),
            ("d", 3),
            ("sil", 0.5),
            ("e", 3),
            ("f", 3),
        ]
    )
    segments = segment_labels(labels)
    assert [s.contexts for s in segments] == [
        ["a", "b"],
        ["sil"],
        ["c", "d", "sil"],
        ["e", "f"],
    ]
    _assert_segments_cover(labels, segments)
    # force_split_threshold is configurable
    segments = segment_labels(labels, force_split_threshold=10.0)
    assert ["sil"] not in [s.contexts for s in segments]
    _assert_segments_cover(labels, segments)


def test_segment_labels_leading_long_silence() -> None:
    labels = _make_labels([("sil", 6), ("a", 3), ("b", 3), ("sil", 0.5), ("c", 6)])
    segments = segment_labels(labels)
    assert segments[0].contexts == ["sil"]
    _assert_segments_cover(labels, segments)


def test_segment_labels_short_tail_after_force_split_is_merged() -> None:
    # documented behaviour: a short last segment is merged into the previous one
    labels = _make_labels([("a", 1), ("b", 1), ("sil", 6), ("c", 1), ("d", 1)])
    segments = segment_labels(labels)
    assert [s.contexts for s in segments] == [["a", "b"], ["sil", "c", "d"]]
    _assert_segments_cover(labels, segments)


_TRAILING_SIL_BUG = (
    "segment_labels: a trailing silence longer than silence_threshold is dropped "
    "and the label before it is duplicated as an extra segment "
    "(`start_indices.append(end_indices[-1])` should refer to the last label)"
)


@pytest.mark.xfail(strict=True, reason=_TRAILING_SIL_BUG)
@pytest.mark.parametrize("tail", [0.5, 6.0])
def test_segment_labels_trailing_silence_is_kept(tail: float) -> None:
    # input: [a b sil c d sil(tail)], expected: every label appears exactly once
    labels = _make_labels(
        [("a", 3), ("b", 3), ("sil", 0.5), ("c", 3), ("d", 3), ("sil", tail)]
    )
    segments = segment_labels(labels)
    _assert_segments_cover(labels, segments)


@pytest.mark.xfail(strict=True, reason=_TRAILING_SIL_BUG)
def test_segment_labels_trailing_silence_only_after_voiced() -> None:
    # input: [a(3) b(3) sil(6)], expected: no loss, no duplication
    labels = _make_labels([("a", 3), ("b", 3), ("sil", 6)])
    segments = segment_labels(labels)
    _assert_segments_cover(labels, segments)


def test_segment_labels_full_context() -> None:
    labels = _make_labels(
        [("a", 3), ("b", 3), ("sil", 0.5), ("c", 3), ("d", 3), ("sil", 0.5), ("e", 1)],
        full=True,
        offset=3,
    )
    segments = segment_labels(labels)
    assert len(segments) == 2
    _assert_segments_cover(labels, segments)


@pytest.mark.parametrize(
    "filename",
    [
        pytest.param(f, marks=pytest.mark.xfail(strict=True, reason=_TRAILING_SIL_BUG))
        if f in ("sample1", "sample2", "sample3")
        else f
        for f in SAMPLES
    ],
)
def test_segment_labels_neutrino_samples(filename: str) -> None:
    labels = hts.load(join(DATA_DIR, "neutrino", f"{filename}_timing.lab"))
    labels = merge_sil(labels)
    segments = segment_labels(labels)
    assert len(segments) > 0
    _assert_segments_cover(labels, segments)

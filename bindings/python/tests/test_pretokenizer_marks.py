r"""Pre-tokenizer patterns and combining marks (#2916).

GPT-2's split pattern matches words with \p{L}+, so it cuts words at every combining mark (\p{M}):
Indic vowel signs and viramas, Thai and Myanmar vowels, Yoruba tone marks. These cases pin that
behavior and check that the mark-aware pattern keeps the same words whole while leaving English as
it was. Each text is the start of Article 1 of the UDHR (Unicode UDHR corpus).
"""

import pytest

from tokenizers import Regex, Tokenizer, models, pre_tokenizers

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
MARK_AWARE_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""
JOINER_AWARE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}\x{200C}\x{200D}]+| ?\p{N}+"""
    r"""| ?[^\s\p{L}\p{M}\p{N}\x{200C}\x{200D}]+|\s+(?!\S)|\s+"""
)

# (language, text, pieces with GPT2_PATTERN, pieces with MARK_AWARE_PATTERN), pieces joined by "|"
CASES = [
    (
        "guj",
        "પ્રતિષ્ઠા અને અધિકારોની દૃષ્ટિએ સર્વ માનવો",
        "પ|્|રત|િ|ષ|્|ઠ|ા| અન|ે| અધ|િ|ક|ા|ર|ો|ન|ી| દ|ૃ|ષ|્|ટ|િ|એ| સર|્|વ| મ|ા|નવ|ો",
        "પ્રતિષ્ઠા| અને| અધિકારોની| દૃષ્ટિએ| સર્વ| માનવો",
    ),
    (
        "tam",
        "மனிதப் பிறிவியினர் சகலரும் சுதந்திரமாகவே",
        "மன|ி|தப|்| ப|ி|ற|ி|வ|ி|ய|ி|னர|்| சகலர|ு|ம|்| ச|ு|தந|்|த|ி|ரம|ா|கவ|ே",
        "மனிதப்| பிறிவியினர்| சகலரும்| சுதந்திரமாகவே",
    ),
    (
        "tha",
        "มนุษย์ทั้งหลายเกิดมามีอิสระและเสมอภาคกัน",
        "มน|ุ|ษย|์|ท|ั้|งหลายเก|ิ|ดมาม|ี|อ|ิ|สระและเสมอภาคก|ั|น",
        "มนุษย์ทั้งหลายเกิดมามีอิสระและเสมอภาคกัน",
    ),
    (
        "mya",
        "လူတိုင်းသည် တူညီ လွတ်လပ်သော ဂုဏ်သိက္ခာဖြင့်",
        "လ|ူ|တ|ို|င|်း|သည|်| တ|ူ|ည|ီ| လ|ွ|တ|်|လပ|်|သ|ော| ဂ|ု|ဏ|်|သ|ိ|က|္|ခ|ာ|ဖ|ြ|င|့်",
        "လူတိုင်းသည်| တူညီ| လွတ်လပ်သော| ဂုဏ်သိက္ခာဖြင့်",
    ),
    (
        "yor",
        "Gbogbo ènìyàn ni a bí ní òmìnira; iyì àti ẹ̀tọ́ kọ̀ọ̀kan sì dọ́gba.",
        "Gbogbo| ènìyàn| ni| a| bí| ní| òmìnira|;| iyì| àti| ẹ|̀|tọ|́| kọ|̀|ọ|̀|kan| sì| dọ|́|gba|.",
        "Gbogbo| ènìyàn| ni| a| bí| ní| òmìnira|;| iyì| àti| ẹ̀tọ́| kọ̀ọ̀kan| sì| dọ́gba|.",
    ),
    (
        "hin",
        "सभी मनुष्यों को गौरव और अधिकारों",
        "सभ|ी| मन|ु|ष|्|य|ों| क|ो| ग|ौ|रव| और| अध|ि|क|ा|र|ों",
        "सभी| मनुष्यों| को| गौरव| और| अधिकारों",
    ),
    (
        "eng",
        "All human beings are born free and equal in dignity and rights.",
        "All| human| beings| are| born| free| and| equal| in| dignity| and| rights|.",
        "All| human| beings| are| born| free| and| equal| in| dignity| and| rights|.",
    ),
]
IDS = [case[0] for case in CASES]


def split_into_pieces(pattern, text, pieces):
    # A WordLevel vocabulary that holds exactly the expected pieces: any other split shows up as [UNK].
    vocab = {"[UNK]": 0, **{piece: i + 1 for i, piece in enumerate(dict.fromkeys(pieces))}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(pattern))
    return tokenizer.compile().tokenize(text)


@pytest.mark.parametrize("lang, text, gpt2_pieces, mark_aware_pieces", CASES, ids=IDS)
def test_gpt2_pattern_cuts_words_at_combining_marks(lang, text, gpt2_pieces, mark_aware_pieces):
    pieces = gpt2_pieces.split("|")
    assert "".join(pieces) == text
    assert split_into_pieces(GPT2_PATTERN, text, pieces) == pieces


@pytest.mark.parametrize("lang, text, gpt2_pieces, mark_aware_pieces", CASES, ids=IDS)
def test_mark_aware_pattern_keeps_words_whole(lang, text, gpt2_pieces, mark_aware_pieces):
    pieces = mark_aware_pieces.split("|")
    assert "".join(pieces) == text
    assert split_into_pieces(MARK_AWARE_PATTERN, text, pieces) == pieces


def test_mark_aware_pattern_leaves_text_without_marks_unchanged():
    _, _, gpt2_pieces, mark_aware_pieces = CASES[IDS.index("eng")]
    assert gpt2_pieces == mark_aware_pieces


# Zero-width joiner (U+200D) and non-joiner (U+200C) are format characters (\p{Cf}), not marks, so the
# mark-aware pattern still splits at them. Written as escapes so the invisible characters stay visible.
JOINER_CASES = [
    ("ben-zwj", "\u0995\u09cd\u200d\u09b7"),  # ক্‍ষ
    ("fas-zwnj", "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"),  # می‌خواهم
]
JOINER_IDS = [case[0] for case in JOINER_CASES]


@pytest.mark.parametrize("lang, text", JOINER_CASES, ids=JOINER_IDS)
def test_mark_aware_pattern_splits_at_joiners(lang, text):
    # Three pieces: the word before the joiner, the joiner on its own, and the word after it.
    joiner = next(i for i, c in enumerate(text) if c in "\u200c\u200d")
    pieces = [text[:joiner], text[joiner], text[joiner + 1 :]]
    assert split_into_pieces(MARK_AWARE_PATTERN, text, pieces) == pieces


@pytest.mark.parametrize("lang, text", JOINER_CASES, ids=JOINER_IDS)
def test_joiner_aware_pattern_keeps_words_whole(lang, text):
    assert split_into_pieces(JOINER_AWARE_PATTERN, text, [text]) == [text]

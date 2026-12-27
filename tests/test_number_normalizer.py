import pytest

from vim2.number_normalizer import NumberNormalizer
from vim2.postprocessing import create_text_postprocessor


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("一百二十三个文件", "123个文件"),
        ("二零二六年九月十八日", "2026年9月18日"),
        ("温度是负三点五度", "温度是-3.5度"),
        ("百分之二十五", "25%"),
        ("twenty five files", "25 files"),
        ("one hundred and six requests", "106 requests"),
        ("version one two three", "version 123"),
        ("code one ten", "code 110"),
        ("negative three point five", "-3.5"),
    ],
)
def test_normalizes_explicit_chinese_and_english_numbers(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "OneDrive 保存了一心一意.txt",
        "已有 123 个文件，版本 2.5",
        "someone mentioned money",
        "vingt cinq fichiers",
        "двадцать пять файлов",
    ],
)
def test_preserves_non_number_words_and_existing_arabic_numbers(
    text: str,
) -> None:
    assert NumberNormalizer().process(text) == text


def test_number_normalizer_can_be_removed_from_postprocessing_pipeline() -> None:
    enabled = create_text_postprocessor(normalize_numbers=True)
    disabled = create_text_postprocessor(normalize_numbers=False)

    assert enabled.process("one hundred files") == "100 files"
    assert disabled.process("one hundred files") == "one hundred files"


def test_joins_spaced_chinese_digits_when_dictating_a_number_sequence() -> None:
    assert NumberNormalizer().process("验证码是一 二 三 四 五") == "验证码是12345"


def test_concatenates_unseparated_chinese_digit_sequence() -> None:
    assert NumberNormalizer().process("一二三四五六七八九零") == "1234567890"


def test_converts_multi_digit_run_before_ordinary_chinese_text() -> None:
    assert NumberNormalizer().process(
        "三五七九和300（三百）"
    ) == "3579和300（300）"


def test_concatenates_atomic_values_when_chinese_expression_is_invalid() -> None:
    assert NumberNormalizer().process(
        "一二三四五六七八九十"
    ) == "12345678910"


def test_converts_numbers_before_classifiers() -> None:
    normalizer = NumberNormalizer()

    assert normalizer.process("我有一个问题") == "我有一个问题"
    assert normalizer.process("一套规则和一个大模型") == "一套规则和一个大模型"
    assert normalizer.process("一月一日一秒一元一米") == "1月1日1秒1元1米"
    assert normalizer.process("一百个文件") == "100个文件"
    assert normalizer.process("三个人") == "3个人"


@pytest.mark.parametrize(
    "text",
    [
        "有一点问题",
        "一点点",
        "九点半",
        "下午三点",
        "三点钟",
        "三点二十分",
        "十点十分",
        "点一下",
        "点一个菜",
        "点个赞",
        "重点。",
        "胜负",
        "正负号",
        "负分",
        "辜负。",
        "一负二",
        "负负得正",
        "十分感谢",
        "十分重要",
        "十分满意",
        "万一出错了怎么办",
        "千万不要忘记",
    ],
)
def test_preserves_common_chinese_phrases_with_dot_negative_or_adverbs(
    text: str,
) -> None:
    assert NumberNormalizer().process(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("零点五", "0.5"),
        ("一点五米", "1.5米"),
        ("负零点二五", "-0.25"),
        ("负十度", "-10度"),
        ("三点一四一五九", "3.14159"),
        ("百分之三点五", "3.5%"),
        ("十分钟", "10分钟"),
        ("十分之一", "10分之1"),
        ("得了十分。", "得了10分。"),
        ("九十分", "90分"),
        ("一千万", "10000000"),
    ],
)
def test_still_normalizes_valid_chinese_decimals_negatives_and_quantities(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected


def test_additional_language_can_be_injected_without_changing_dispatcher() -> None:
    class ExampleLanguageAdapter:
        def process(self, text: str) -> str:
            return text.replace("deux", "2")

    normalizer = NumberNormalizer(adapters=[ExampleLanguageAdapter()])

    assert normalizer.process("deux fichiers") == "2 fichiers"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("零零七", "007"),
        ("零一零", "010"),
        ("验证码零零七", "验证码007"),
        ("零点五", "0.5"),
    ],
)
def test_preserves_leading_zeros_in_pure_chinese_digit_sequences(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "略知一二事",
        "一两次不行，等三两天",
        "两三个",
        "三五天",
        "七八个人",
        "大约四五次",
        "五六分钟",
        "六七项任务",
        "八九成",
    ],
)
def test_preserves_common_two_char_chinese_approximate_number_phrases(
    text: str,
) -> None:
    assert NumberNormalizer().process(text) == text


def test_still_normalizes_two_char_digits_not_followed_by_chinese_noun() -> None:
    assert NumberNormalizer().process("编号三五。") == "编号35。"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("电话号码是幺三八零零幺三八零零零", "电话号码是13800138000"),
        ("我刚报了一串电话号码，幺三八零零幺0。", "我刚报了一串电话号码，1380010。"),
        ("138001380幺0", "13800138010"),
        ("验证码是幺 二 三", "验证码是123"),
        ("老幺和幺妹别出幺蛾子", "老幺和幺妹别出幺蛾子"),
        ("通常会说同意而不是统一。", "通常会说同意而不是统一。"),
        ("这是唯一且单一的方案，周一逐一核对。", "这是唯一且单一的方案，周一逐一核对。"),
    ],
)
def test_normalizes_yao_in_digit_sequences_without_affecting_ordinary_words(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pick one and two", "pick one and two"),
        ("pick twenty and five", "pick twenty and five"),
        ("one hundred and six", "106"),
        ("two thousand and five", "2005"),
    ],
)
def test_english_and_is_not_blindly_concatenated(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no one knows", "no one knows"),
        ("this one works", "this one works"),
        ("that one failed", "that one failed"),
        ("which one should we use", "which one should we use"),
        ("each one passes", "each one passes"),
        ("every one counts", "every one counts"),
        ("any one works", "any one works"),
        ("another one arrived", "another one arrived"),
        ("some one called", "some one called"),
        ("the one we picked", "the one we picked"),
        ("one of the best", "one of the best"),
        ("One of us", "One of us"),
        ("version one two three", "version 123"),
        ("code one ten", "code 110"),
        ("twenty five files", "25 files"),
        ("the one hundred files", "the 100 files"),
    ],
)
def test_protects_english_pronoun_one_without_breaking_number_phrases(
    text: str, expected: str
) -> None:
    assert NumberNormalizer().process(text) == expected

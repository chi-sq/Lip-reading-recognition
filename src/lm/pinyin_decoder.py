from collections import defaultdict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class PinyinToChineseDecoder:
    """Convert pinyin sequence to Chinese characters using language model."""

    def __init__(
        self,
        beam_size: int = 5,
        model_name: str = "bert-base-chinese",
        device: str = "mps",
    ):
        self.beam_size = beam_size
        self.device = device
        self._build_pinyin_map()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32
        ).to(device)
        self.model.eval()

    def _build_pinyin_map(self):
        char_map = defaultdict(list)
        mappings = {
            "wo": ["我"],
            "ni": ["你", "尼", "泥"],
            "ai": ["爱", "埃", "哀"],
            "hao": ["好", "号", "毫"],
            "shi": ["是", "时", "事", "十", "石"],
            "de": ["的", "得", "地", "德"],
            "bu": ["不", "部", "步"],
            "le": ["了", "乐", "勒"],
            "zai": ["在", "再"],
            "you": ["有", "又", "由", "友"],
            "ren": ["人", "任", "认"],
            "da": ["大", "打", "达"],
            "zhong": ["中", "种", "重"],
            "guo": ["国", "过", "果"],
            "shang": ["上", "商", "伤"],
            "xia": ["下", "夏", "吓"],
            "xie": ["谢", "些", "写", "鞋"],
            "jian": ["见", "间", "件", "建"],
            "mian": ["面", "免", "棉"],
            "tian": ["天", "田", "填"],
            "ming": ["明", "名", "命"],
            "bai": ["白", "百", "败"],
            "jin": ["今", "进", "近", "金"],
            "sheng": ["生", "声", "升"],
            "qi": ["起", "七", "期", "气"],
            "lai": ["来", "赖"],
            "zi": ["子", "自", "字"],
            "jiu": ["就", "九", "久", "酒"],
            "yao": ["要", "药", "腰"],
            "men": ["们", "门"],
            "shuo": ["说"],
            "kan": ["看", "刊"],
            "xiao": ["小", "笑", "校"],
            "xiang": ["想", "向", "像", "香"],
            "neng": ["能"],
            "zuo": ["做", "作", "坐", "左"],
            "hui": ["会", "回", "汇"],
            "chu": ["出", "处", "初"],
            "li": ["里", "力", "李", "理"],
            "fang": ["方", "放", "房"],
            "xian": ["现", "先", "线", "县"],
            "chang": ["长", "唱", "场"],
            "gong": ["工", "公", "功"],
            "tong": ["同", "通", "痛"],
            "duo": ["多", "夺"],
            "shui": ["水", "谁", "睡"],
            "wang": ["王", "往", "网", "忘"],
            "wen": ["文", "问", "闻"],
            "xin": ["心", "新", "信"],
            "si": ["四", "死", "思"],
        }
        for py, chars in mappings.items():
            char_map[py].extend(chars)
        self.pinyin_map = char_map

    def get_candidates(self, py_syllable: str) -> list[str]:
        return self.pinyin_map.get(py_syllable, [])

    @torch.no_grad()
    def score_sequence(self, chars: str) -> float:
        if not chars.strip():
            return -float("inf")
        enc = self.tokenizer(chars, return_tensors="pt").to(self.device)
        outputs = self.model(**enc, labels=enc["input_ids"])
        return -outputs.loss.item()

    def decode_beam_search(
        self, pinyin_sequence: list[str], beam_size: int | None = None
    ) -> str:
        if beam_size is None:
            beam_size = self.beam_size
        if not pinyin_sequence:
            return ""

        beams = [("", 0.0)]

        for py in pinyin_sequence:
            candidates = self.get_candidates(py)
            if not candidates:
                candidates = [py]

            new_beams = []
            for text, score in beams:
                for ch in candidates:
                    new_text = text + ch
                    new_score = score + self.score_sequence(new_text)
                    new_beams.append((new_text, new_score))

            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]

        return beams[0][0] if beams else ""

    def decode_greedy(self, pinyin_sequence: list[str]) -> str:
        result = []
        for py in pinyin_sequence:
            cands = self.get_candidates(py)
            result.append(cands[0] if cands else py)
        return "".join(result)

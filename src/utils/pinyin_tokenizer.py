import json
from pathlib import Path


class PinyinTokenizer:
    """Maps between pinyin syllables and token IDs.

    Special tokens:
        0: <pad>
        1: <bos> (beginning of sequence)
        2: <eos> (end of sequence)
        3: <blank> (CTC blank)
        4+: actual pinyin syllables
    """

    PAD = 0
    BOS = 1
    EOS = 2
    BLANK = 3

    def __init__(self):
        self.specials = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<blank>": 3}
        self.idx_to_token: dict[int, str] = dict(self.specials)
        self.token_to_idx: dict[str, int] = {v: k for k, v in self.specials.items()}

        pinyins = [
            "a", "ai", "an", "ang", "ao",
            "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian",
            "biao", "bie", "bin", "bing", "bo", "bu",
            "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai",
            "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou",
            "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci",
            "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
            "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di",
            "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan",
            "dui", "dun", "duo",
            "e", "ei", "en", "eng", "er",
            "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
            "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong",
            "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
            "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong",
            "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
            "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong",
            "jiu", "ju", "juan", "jue", "jun",
            "ka", "kai", "kan", "kang", "kao", "ke", "ken", "keng", "kong", "kou",
            "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
            "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia",
            "lian", "liang", "liao", "lie", "lin", "ling", "liu", "long", "lou",
            "lu", "luan", "lun", "luo", "lv", "lve",
            "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi",
            "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
            "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni",
            "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou",
            "nu", "nuan", "nuo", "nv", "nve",
            "o", "ou",
            "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian",
            "piao", "pie", "pin", "ping", "po", "pou", "pu",
            "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong",
            "qiu", "qu", "quan", "que", "qun",
            "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru",
            "ruan", "rui", "run", "ruo",
            "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai",
            "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou",
            "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si",
            "song", "sou", "su", "suan", "sui", "sun", "suo",
            "ta", "tai", "tan", "tang", "tao", "te", "teng", "ti", "tian", "tiao",
            "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
            "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
            "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong",
            "xiu", "xu", "xuan", "xue", "xun",
            "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong",
            "you", "yu", "yuan", "yue", "yun",
            "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha",
            "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi",
            "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui",
            "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
        ]
        for py in pinyins:
            idx = len(self.idx_to_token)
            self.idx_to_token[idx] = py
            self.token_to_idx[py] = idx

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def encode(self, pinyins: list[str]) -> list[int]:
        return [self.token_to_idx.get(py, self.BLANK) for py in pinyins]

    def decode(self, ids: list[int], skip_special: bool = True) -> list[str]:
        result = []
        for tid in ids:
            token = self.idx_to_token.get(tid, "<unk>")
            if skip_special and tid in (self.PAD, self.BOS, self.EOS, self.BLANK):
                continue
            result.append(token)
        return result

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"token_to_idx": self.token_to_idx}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "PinyinTokenizer":
        tokenizer = cls.__new__(cls)
        with open(path, "r") as f:
            data = json.load(f)
        tokenizer.specials = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<blank>": 3}
        tokenizer.token_to_idx = data["token_to_idx"]
        tokenizer.idx_to_token = {v: k for k, v in data["token_to_idx"].items()}
        return tokenizer

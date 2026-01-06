import pandas as pd
import random
import re
from typing import Dict, List, Tuple


class Config:
    INPUT_CSV_PATH = r"训练集结果_test.csv"
    OUTPUT_CSV_PATH = r"训练集结果_test_change.csv"

    ENCODING = "utf-8-sig"

    MAX_MODIFICATIONS_PER_SENTENCE = 9
    MODIFICATION_TYPES = ["glyph_similar", "character_split", "synonym"]

    GLYPH_SIMILAR_DICT: Dict[str, List[str]] = {
        # 经典形近字
        "张": ["張", "帳", "章", "胀"],
        "强": ["強", "彊", "僵", "襁"],
        "李": ["裏", "理", "礼", "狸"],
        "王": ["玉", "玊", "主", "壬"],
        "小": ["尛", "少", "尘", "尖"],
        "米": ["粜", "粟", "迷", "咪"],
        "木": ["术", "本", "未", "末"],
        "日": ["目", "曰", "白", "曰"],
        "口": ["囗", "曰", "中", "日"],
        "人": ["入", "八", "乂", "儿"],
        # 形近易错字
        "辨": ["辩", "辫", "瓣", "办"],
        "己": ["已", "巳", "乙", "兀"],
        "即": ["既", "唧", "即位", "既然"],
        "折": ["拆", "析", "折", "诉"],
        "崇": ["祟", "宗", "嵩", "祟"],
        "钓": ["钩", "钩", "钓", "约"],
        "燥": ["躁", "澡", "噪", "藻"],
        "贪": ["贫", "贪", "念", "令"],
        "眨": ["贬", "泛", "眨", "砭"],
        "洒": ["酒", "晒", "洒", "茜"],
        # 简繁体/中日形近字
        "裏": ["里", "理", "裏", "厘"],
        "麺": ["面", "缅", "腼", "面"],
        "後": ["后", "诟", "逅", "候"],
        "鬆": ["松", "淞", "忪", "讼"],
        "徵": ["征", "证", "症", "怔"],
        "於": ["于", "淤", "迂", "纡"],
        "畫": ["画", "昼", "劃", "劃"],
        "葉": ["叶", "协", "汁", "晔"],
        "風": ["风", "凤", "讽", "枫"],
        "雲": ["云", "芸", "耘", "运"],
        "河": ["何", "可", "呵", "坷"],
        "湖": ["胡", "糊", "蝴", "瑚"],
        "江": ["红", "虹", "讧", "冮"],
        "山": ["出", "仙", "讪", "灿"],
        "水": ["永", "氷", "泉", "氺"],
        "火": ["灭", "炎", "焱", "伙"],
        "土": ["士", "干", "王", "圡"],
        "金": ["全", "今", "钅", "金"],
        "银": ["垠", "限", "很", "狠"],
        "铜": ["洞", "桐", "筒", "酮"],
    }

    CHARACTER_SPLIT_DICT: Dict[str, str] = {
        # 左右结构
        "明": "日 月",
        "行": "彳 亍",
        "彩": "采 彡",
        "衍": "彳 氵 亍",
        "解": "角 刀 牛",
        "谢": "言 身 寸",
        "做": "亻 故",
        "例": "亻 列",
        "休": "人 木",
        "河": "氵 可",
        "湖": "氵 胡",
        "江": "氵 工",
        "灯": "火 丁",
        "烧": "火 尧",
        "铜": "钅 同",
        "银": "钅 艮",
        # 上下结构
        "字": "宀 子",
        "花": "艹 化",
        "菜": "艹 采",
        "星": "日 生",
        "音": "立 日",
        "景": "日 京",
        "冒": "曰 目",
        "安": "宀 女",
        "家": "宀 豕",
        "宝": "宀 玉",
        # 左中右结构
        "街": "彳 圭 亍",
        "做": "亻 古 攵",
        "班": "王 刀 王",
        "瓣": "辛 瓜 辛",
        "谢": "言 身 寸",
        "树": "木 又 寸",
        "狱": "犭 言 犬",
        "掰": "手 分 手",
        "喇": "口 剌 口",
        "渺": "氵 目 少",
        # 包围结构
        "国": "囗 玉",
        "围": "囗 韦",
        "困": "囗 木",
        "园": "囗 元",
        "圆": "囗 员",
        "圈": "囗 卷",
        "匾": "匚 扁",
        "匣": "匚 甲",
        "区": "匚 乂",
        "句": "勹 口",
        # 特殊结构
        "赢": "亡 口 月 贝 凡",
        "齉": "鼻 囊",
        "龘": "龍 龍 龍",
        "靐": "雷 雷 雷",
        "淼": "水 水 水",
        "森": "木 木 木",
        "晶": "日 日 日",
        "品": "口 口 口",
        "矗": "直 直 直",
        "毳": "毛 毛 毛",
    }

    SYNONYM_DICT: Dict[str, List[str]] = {
        # 日常场景
        "咨询": ["询问", "咨询", "问询", "征询", "垂询"],
        "办理": ["处理", "经办", "办理", "操办", "料理"],
        "提供": ["供给", "供应", "给予", "提供", "供给"],
        "确认": ["核实", "确认", "查证", "核定", "认定"],
        "方便": ["便捷", "便利", "顺手", "省心", "省事"],
        "快速": ["快捷", "迅速", "极速", "火速", "飞速"],
        "安全": ["平安", "稳妥", "安全", "安稳", "牢靠"],
        "信息": ["资料", "讯息", "信息", "数据", "资讯"],
        "服务": ["服务", "效劳", "服务", "服侍", "招待"],
        "申请": ["申领", "申请", "申办", "申报", "请求"],
        # 金融/诈骗场景
        "转账": ["划转", "汇款", "转账", "汇兑", "划拨"],
        "账户": ["帐号", "账户", "户头", "账号", "账户"],
        "资金": ["款项", "资金", "钱财", "资金", "款额"],
        "贷款": ["借贷", "放贷", "贷款", "信贷", "拆借"],
        "退款": ["退费", "退款", "返还", "退钱", "退回"],
        "充值": ["缴费", "充值", "缴存", "充钱", "续费"],
        "提现": ["取现", "提现", "提款", "兑现", "提取"],
        "密码": ["口令", "密码", "密钥", "暗码", "密码"],
        "验证码": ["校验码", "验证码", "验证码", "校验码", "认证码"],
        "银行卡": ["储蓄卡", "银行卡", "借记卡", "信用卡", "银联卡"],
        # 办公/服务场景
        "审批": ["核准", "审批", "审核", "审定", "批复"],
        "提交": ["上报", "提交", "呈报", "报送", "递交"],
        "反馈": ["回复", "反馈", "回应", "回馈", "反映"],
        "通知": ["告知", "通知", "通告", "通报", "告知"],
        "安排": ["布置", "安排", "部署", "安置", "筹划"],
        "协调": ["调和", "协调", "调解", "协商", "斡旋"],
        "统计": ["汇总", "统计", "归集", "统计", "汇总"],
        "查询": ["查询", "查询", "查找", "查阅", "查问"],
        "修改": ["修正", "修改", "更改", "改动", "修订"],
        "完成": ["竣工", "完成", "完结", "落成", "告终"],
        "购买": ["购置", "采购", "购买", "选购", "采买"],
        "销售": ["售卖", "销售", "发售", "推销", "售卖"],
        "修理": ["修缮", "维修", "修理", "修护", "修补"],
        "清洁": ["清扫", "清洁", "清理", "洁净", "保洁"],
        "运输": ["运送", "运输", "运载", "搬运", "输送"],
        "存储": ["储存", "存储", "积存", "保存", "囤积"],
        "沟通": ["交流", "沟通", "交谈", "洽谈", "磋商"],
        "学习": ["研习", "学习", "钻研", "攻读", "进修"],
        "工作": ["任职", "工作", "就业", "任职", "从业"],
        "生活": ["生计", "生活", "生存", "生涯", "日子"],
    }

    # 保护关键信息
    PROTECTED_KEYWORDS = [
        "链接", "身份证", "银行卡", "验证码", "转账", "贷款", "退款",
        "客服", "银行", "诈骗", "账户", "资金", "密码", "预留手机号",
        "二维码", "支付", "充值", "提现", "账户余额", "交易记录",
        "验证码短信", "身份信息", "银行卡号", "有效期", "CVV码", "网银"
    ]


class DialogueRewriter:
    def __init__(self, config: Config):
        self.config = config
        self.protected_pattern = re.compile("|".join(re.escape(word) for word in config.PROTECTED_KEYWORDS))

    def _get_random_modification_type(self) -> str:
        return random.choice(self.config.MODIFICATION_TYPES)

    def _modify_glyph_similar(self, sentence: str) -> str:
        chars = list(sentence)
        modified = 0
        for i, char in enumerate(chars):
            if modified >= self.config.MAX_MODIFICATIONS_PER_SENTENCE:
                break
            if char in self.config.GLYPH_SIMILAR_DICT and not self._is_in_protected(char, sentence):
                chars[i] = random.choice(self.config.GLYPH_SIMILAR_DICT[char])
                modified += 1
        return "".join(chars)

    def _modify_character_split(self, sentence: str) -> str:
        modified = 0
        for char, split_chars in self.config.CHARACTER_SPLIT_DICT.items():
            if modified >= self.config.MAX_MODIFICATIONS_PER_SENTENCE:
                break
            if char in sentence and not self._is_in_protected(char, sentence):
                sentence = sentence.replace(char, split_chars, 1)
                modified += 1
        return sentence

    def _modify_synonym(self, sentence: str) -> str:
        words = sentence.split()
        modified = 0
        for i, word in enumerate(words):
            if modified >= self.config.MAX_MODIFICATIONS_PER_SENTENCE:
                break
            if word in self.config.SYNONYM_DICT and not self._is_in_protected(word, sentence):
                words[i] = random.choice(self.config.SYNONYM_DICT[word])
                modified += 1
        return " ".join(words)

    def _is_in_protected(self, token: str, sentence: str) -> bool:
        if token in self.config.PROTECTED_KEYWORDS:
            return True
        for protected in self.config.PROTECTED_KEYWORDS:
            if token in protected or protected in token:
                return True
            if re.search(f"{token}\\W+{protected}", sentence) or re.search(f"{protected}\\W+{token}", sentence):
                return True
        return False

    def _split_sentences(self, dialogue: str) -> List[str]:
        pure_text = re.sub(r"\"|\|.*?\|", "", dialogue)
        pure_text = re.sub(r"音频内容：", "", pure_text)
        sentences = re.split(r"[。！？；，、]", pure_text)
        return [s.strip() for s in sentences if s.strip()]

    def _merge_sentences(self, original_dialogue: str, modified_sentences: List[str]) -> str:
        original_parts = re.split(r"([。！？；，、])", original_dialogue)
        merged = []
        sent_idx = 0
        for part in original_parts:
            if part in ["。", "！", "？", "；", "，", "、"]:
                merged.append(part)
            elif part.strip() and sent_idx < len(modified_sentences):
                merged.append(modified_sentences[sent_idx])
                sent_idx += 1
            elif part.strip():
                merged.append(part)
        return "".join(merged)

    def rewrite_dialogue(self, dialogue: str) -> str:
        if not dialogue.strip():
            return dialogue
        sentences = self._split_sentences(dialogue)
        modified_sentences = []
        for sent in sentences:
            if not sent:
                modified_sentences.append(sent)
                continue
            mod_type = self._get_random_modification_type()
            if mod_type == "glyph_similar":
                modified_sent = self._modify_glyph_similar(sent)
            elif mod_type == "character_split":
                modified_sent = self._modify_character_split(sent)
            else:
                modified_sent = self._modify_synonym(sent)
            modified_sentences.append(modified_sent)
        return self._merge_sentences(dialogue, modified_sentences)


def main():
    config = Config()
    rewriter = DialogueRewriter(config)

    try:
        # 读取原始CSV
        df = pd.read_csv(
            config.INPUT_CSV_PATH,
            encoding=config.ENCODING,
            dtype=str,
            keep_default_na=False
        )

        # 校验关键字段
        if "specific_dialogue_content" not in df.columns:
            raise ValueError("原始CSV缺少必要字段：specific_dialogue_content")

        # 执行改写
        df["specific_dialogue_content"] = df["specific_dialogue_content"].apply(rewriter.rewrite_dialogue)

        # 保存结果
        df.to_csv(
            config.OUTPUT_CSV_PATH,
            encoding=config.ENCODING,
            index=False,
            quoting=1
        )

        print("✅改写完成！")
        print(
            f"📊 字典规模：形近字{len(config.GLYPH_SIMILAR_DICT)}组 | 字形拆分{len(config.CHARACTER_SPLIT_DICT)}组 | 同义词{len(config.SYNONYM_DICT)}组")
        print(f"📁 输出文件：{config.OUTPUT_CSV_PATH}")

    except Exception as e:
        print(f"❌ 执行错误：{str(e)}")


if __name__ == "__main__":
    main()
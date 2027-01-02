# SPDX-License-Identifier: GPL-3.0-only
"""Strict offline grammar for a single short character performance."""

import re
import unicodedata

_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_NUMBER = r"(?:[0-9]+|[零〇一二两三四五六七八九十]+)"
_COUNT = rf"({_NUMBER})(?:次|下|遍|回)"
_REPEAT = re.compile(rf"(?:重复|连续)?{_COUNT}")
_SECONDS = re.compile(
    rf"(?:总时长|总长|时长|总共|一共|共计|总计|全程|用时|持续|共|用|在)?(?:为|是|:)?"
    rf"({_NUMBER})(?:秒钟?|[sS])(?:内)?(?:的?(?:小动画|动画|短片|视频))?"
)
_PREFIX = re.compile(
    r"请帮我|帮我|给我|我要|我想|麻烦|请|制作一段|做一段|来一段|生成一段|生成一个|制作一个|做一个|"
    r"紧接着|接下来|接着|然后|随后|之后|后再|最后|首先|先|再|并且|并|"
    r"当前选中的角色|选中的角色|当前角色|这个角色|角色模型|人物模型|这个模型|"
    r"让|使|模特|角色|人物|模型|她|他|它"
)
_REPAIR = re.compile(
    r"(?P<no>不需要|不要|不用|无需|跳过|不必|别|不)?"
    r"(?:自动)?(?:修复好?|修好|修理|修正|修补|修)(?:一下)?(?:这个|当前的?)?(?:角色模型|模型|角色|权重|绑定)?"
)
_KEEP_MODEL = re.compile(r"保留(?:原始|原)(?:模型|绑定|权重)")
_CAMERA = re.compile(
    r"(?:(?:把|将)?(?:镜头|摄像机|相机)(?:请|要)?(?:设置为|改为|切换到|切到|用|为|是|:)?"
    r"(?:慢慢地?|逐渐|渐渐|缓缓|缓慢地?|慢速)?"
    r"(?:(?P<PUSH>向前推进|往前推进|往前推|推进|推近|拉近|向前推|推入|前推)|"
    r"(?P<PULL>向后拉远|往后拉远|往后拉|向后拉|拉远|拉开|拉出|后退|后拉)|"
    r"(?P<FULL>全身景?|全景)|(?P<MID>半身景?|中景)|"
    r"(?P<KEEP>保持不动|保持原样|保持原位|保持不变|不动|固定|不变|静止)))"
)
_SHOTS = (
    ("MID_PUSH", re.compile(r"(?:用|切到|切换到)?(?:中景|半身)镜头(?:缓慢|缓缓|慢慢地?)?(?:推近|推进|拉近)")),
    (
        "KEEP",
        re.compile(
            r"固定镜头|保持(?:原有|原)?镜头(?:不变|不动)?|(?:不要|不用|不|别)(?:动|改|调整|改变|切换)镜头"
        ),
    ),
    ("FULL", re.compile(r"(?:用|切到|切换到)?(?:全身|全景)(?:镜头|景别)?")),
    ("MID", re.compile(r"(?:用|切到|切换到)?(?:中景|半身)(?:镜头|景别)?")),
    ("PUSH", re.compile(r"(?:慢慢|缓缓|缓慢)?(?:推近|推进|拉近|推)镜头")),
    ("PULL", re.compile(r"(?:慢慢|缓缓|缓慢)?(?:拉远|拉开|拉出|后拉)镜头")),
)


def _direction(side):
    return re.compile(
        rf"(?:向|朝|往)?{side}(?:边|侧|方)?(?:转头看|看|转头)|"
        rf"(?:看向?|转头看向?|转头向|转向|把头转向|头转向){side}(?:边|侧|方)?(?:看)?"
    )


def _tilt(side):
    return re.compile(
        rf"(?:向|朝|往)?{side}(?:边|侧)?(?:歪头|偏头|侧头)|"
        rf"(?:把头|头部|头)(?:向|朝|往){side}(?:边|侧)?(?:歪|偏|倾斜)|"
        rf"(?:把头歪|头歪|歪头|偏头)(?:向|朝|往){side}(?:边|侧)?"
    )


_ACTIONS = (
    ("LOOK_LEFT", _direction("左")),
    ("LOOK_RIGHT", _direction("右")),
    ("TILT_LEFT", _tilt("左")),
    ("TILT_RIGHT", _tilt("右")),
    (
        "CENTER",
        re.compile(
            r"(?:头部|头|视线)?(?:回正|转回正面|回到正中|回到中间|回到正面|回到正前方)|"
            r"(?:看向?|面朝|面向|转向)(?:正前方|前方|正面|镜头)|正视前方|向前看"
        ),
    ),
    ("BLINK", re.compile(rf"眨(?:眨|个|{_COUNT})?眼睛?")),
    ("NOD", re.compile(rf"点(?:点|个|{_COUNT})?头")),
    ("SHAKE", re.compile(rf"摇(?:摇|个|{_COUNT})?头")),
    ("BOW", re.compile(rf"(?:弯腰)?鞠(?:个|一|{_COUNT})?躬")),
    (
        "WAIT",
        re.compile(
            r"稍微停顿|稍等一下|稍等|稍停|停顿|暂停|停一下|停一会儿?|等一下|等一会儿?|保持不动|静止|等待"
        ),
    ),
)
_LEAD_COUNT = re.compile(rf"(?:连续|重复|连着)?{_COUNT}")
_SEPARATOR = re.compile(r"[,，、。;；!！\n]+|\.(?![0-9])")


def _fail(why, part):
    raise ValueError(f"{why}「{part}」。请改写这部分，或交给智能体处理。")


def _number(text):
    if text.isascii() and len(text) <= 3:
        return int(text)
    if text in _DIGITS:
        return _DIGITS[text]
    if re.fullmatch(r"[一二三四五六七八九]?十[一二三四五六七八九]?", text):
        before, after = text.split("十")
        return _DIGITS.get(before, 1) * 10 + _DIGITS.get(after, 0)
    _fail("不支持的数字", text)


def _action(part):
    lead = _LEAD_COUNT.match(part)
    start = lead.end() if lead else 0
    if not lead:
        prefix = re.match(r"连续|连着|轻轻地?|慢慢地?|缓慢地?|缓缓|连", part)
        if prefix:
            start = prefix.end()
    for key, pattern in _ACTIONS:
        hit = pattern.match(part, start)
        if not hit:
            continue
        tail = _REPEAT.match(part, hit.end())
        end = tail.end() if tail else hit.end()
        counts = [
            v
            for v in (
                lead.group(1) if lead else None,
                hit.group(1) if hit.groups() else None,
                tail.group(1) if tail else None,
            )
            if v is not None
        ]
        if len(counts) > 1:
            _fail("重复次数有冲突", part[:end])
        times = _number(counts[0]) if counts else 1
        if not 1 <= times <= 12:
            _fail("单个动作只支持重复 1 至 12 次", part[:end])
        return key, times, end
    _fail("本地不支持这段动作或指令", part)


def parse(text):
    """Parse the whole line or fail. This function never edits a scene or calls an agent."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请先输入动作，例如“向左看，再点头两次”。")
    script = unicodedata.normalize("NFKC", text)
    beats = []
    camera = seconds = repair = timed_action = None
    for clause in _SEPARATOR.split(script):
        part = re.sub(r"\s+", "", clause)
        while part:
            original = part
            while prefix := _PREFIX.match(part):
                part = part[prefix.end() :]
            if not part:
                _fail("指令缺少后续内容", original)
            if duration := _SECONDS.match(part):
                if seconds is not None:
                    _fail("只能指定一次总时长", duration.group())
                seconds = _number(duration.group(1))
                if not 2 <= seconds <= 30:
                    _fail("总时长需要 2 至 30 个整秒", duration.group())
                part = part[duration.end() :]
                continue
            match = _REPAIR.match(part) or _KEEP_MODEL.match(part)
            if match:
                enabled = match.re is _REPAIR and not match.group("no")
                if repair is not None and repair != enabled:
                    _fail("是否修复的要求有冲突", match.group())
                repair = enabled
                part = part[match.end() :]
                continue
            shot = _CAMERA.match(part)
            if shot:
                key = shot.lastgroup
            else:
                for key, pattern in _SHOTS:
                    shot = pattern.match(part)
                    if shot:
                        break
            if shot:
                if camera is not None:
                    _fail("一段动画只支持一个镜头方案", shot.group())
                camera = key
                part = part[shot.end() :]
                continue
            if timed_action:
                _fail("多动作仅支持整段总时长，不能分别计时", timed_action)
            key, times, end = _action(part)
            if len(beats) + times > 12:
                _fail("整段动画最多支持 12 个动作", part[:end])
            if re.match(rf"(?:持续)?{_NUMBER}(?:秒|[sS])", part[end:]):
                timed_action = part
                if key == "WAIT":
                    _fail("不能单独指定停顿时长，请另写整段总时长", part)
            beats.extend([key] * times)
            part = part[end:]
    if not beats:
        _fail("没有找到支持的角色动作", text.strip())
    minimum = (len(beats) * 3 + 4) // 5
    if seconds is not None and seconds < minimum:
        _fail(f"{len(beats)} 个动作至少需要 {minimum} 秒，当前时长不足", f"{seconds}秒")
    return dict(
        beats=",".join(beats),
        camera=camera or "KEEP",
        seconds=seconds or max(5, minimum),
        repair=True if repair is None else repair,
    )

"""Optional Chinese short-answer templates for a subset of English VQA records."""

import argparse
from collections import Counter
from pathlib import Path
import re

import torch


# Only records whose question and answer both map to the vocabulary are retained.
def lexicon(entries):
    return dict(pair.split(":") for pair in entries.split())


animals = lexicon("""dog:狗 puppy:小狗 cat:猫 kitten:小猫 bird:鸟 horse:马 sheep:羊 cow:牛 elephant:大象
bear:熊 zebra:斑马 giraffe:长颈鹿 duck:鸭子 goat:山羊 monkey:猴子 panda:熊猫 deer:鹿
pig:猪 rabbit:兔子 lion:狮子 animal:动物 chicken:鸡 seagull:海鸥""")
objects = {
    **animals,
    **lexicon("""car:汽车 van:面包车 truck:卡车 vehicle:车 train:火车 plane:飞机 airplane:飞机
bus:公交车 taxi:出租车 bicycle:自行车 bike:自行车 motorcycle:摩托车 boat:船 ship:船 kite:风筝
sign:标志牌 clock:钟表 light:灯 umbrella:伞 chair:椅子 couch:沙发 bench:长椅 bed:床 table:桌子
person:人 people:人 man:男人 woman:女人 boy:男孩 girl:女孩 child:孩子 kid:孩子 player:球员
surfer:冲浪者 skier:滑雪者 snowboarder:滑雪者 rider:骑手 lady:女士 baby:婴儿
hat:帽子 shirt:上衣 jacket:夹克 pants:裤子 dress:裙子 shoe:鞋子 tie:领带 helmet:头盔
bag:包 backpack:背包 hair:头发 sky:天空 water:水 grass:草地 snow:雪 tree:树 flower:花 cloud:云
wall:墙 floor:地板 door:门 roof:屋顶 building:建筑物 house:房子 window:窗户
plate:盘子 ball:球 skateboard:滑板 surfboard:冲浪板 racket:球拍 frisbee:飞盘 bat:球棒
bottle:瓶子 glass:玻璃杯 cup:杯子 bowl:碗 apple:苹果 banana:香蕉 orange:橙子 pizza:披萨
sandwich:三明治 cake:蛋糕 donut:甜甜圈 carrot:胡萝卜 laptop:笔记本电脑 computer:电脑
phone:手机 camera:相机 book:书 tv:电视 refrigerator:冰箱 sink:水槽 toilet:马桶 towel:毛巾
flag:旗帜 suitcase:行李箱"""),
}
colors = lexicon("""red:红色 green:绿色 blue:蓝色 black:黑色 white:白色 purple:紫色 yellow:黄色
pink:粉色 brown:棕色 orange:橙色 gray:灰色 grey:灰色 silver:银色 gold:金色 tan:浅棕色""")
sports = lexicon("""tennis:网球 soccer:足球 basketball:篮球 baseball:棒球 football:橄榄球
skiing:滑雪 skateboarding:滑板 snowboarding:单板滑雪 surfing:冲浪 frisbee:飞盘 hockey:冰球
golf:高尔夫 volleyball:排球 swimming:游泳 biking:骑车""")
actions = {
    **sports,
    **lexicon("""sitting:坐着 standing:站着 running:跑步 walking:走路 jumping:跳跃
sleeping:睡觉 eating:吃东西 playing:玩耍 cooking:做饭 drinking:喝水 reading:阅读
flying:飞行 riding:骑行 talking:说话 smiling:微笑 working:工作 watching:观看"""),
}
plural = lexicon("men:man women:woman children:child buses:bus horses:horse babies:baby")
yes_no = lexicon("yes:是 no:否")


def noun(text):
    if text in objects:
        return objects[text]
    return objects.get(plural.get(text, text.removesuffix("s")))


def translate(text, answer):
    q = text.strip().lower().rstrip("?. ")
    a = answer.strip().lower()
    if q in (
        "what animal is this",
        "what kind of animal is this",
        "what animal is pictured",
        "what animal is in the picture",
        "what type of animal is this",
        "what is this animal",
    ):
        return ("animal", ("图中有什么动物？", "这是什么动物？", "图里的动物是什么？"), animals.get(a))
    if q in (
        "what sport is this",
        "what sport is being played",
        "what sport is shown",
        "what sport are they playing",
        "what sport is this person playing",
    ):
        return ("sport", ("图中是什么运动？", "他们在进行什么运动？", "这是什么运动？"), sports.get(a))
    m = re.fullmatch(r"what (?:color|colour) (?:is|are) (?:the |this |these )?([a-z]+)", q)
    if m and (obj := noun(m[1])):
        return ("color", (f"{obj}是什么颜色的？", f"图中{obj}是什么颜色？", f"{obj}是什么颜色？"), colors.get(a))
    m = re.fullmatch(
        r"how many ([a-z]+)(?: (?:are there|are visible|do you see|can you see|are shown))?(?: (?:in|on) (?:this|the) (?:image|picture|photo|scene))?",
        q,
    )
    if m and (obj := noun(m[1])) and a.isdigit():
        measure = "个"
        if obj in animals.values():
            measure = "只"
        elif obj in ("汽车", "卡车", "自行车", "摩托车", "公交车"):
            measure = "辆"
        return ("count", (f"图中有几{measure}{obj}？", f"有多少{obj}？", f"图里有几{measure}{obj}？"), a)
    m = re.fullmatch(r"what (?:is|are) (?:the |this |these )?([a-z]+) (doing|holding)", q)
    if m and (obj := noun(m[1])):
        if m[2] == "doing":
            return ("action", (f"{obj}在做什么？", f"图中{obj}在干什么？"), actions.get(a))
        return ("holding", (f"{obj}拿着什么？", f"{obj}手里有什么？"), objects.get(a))
    m = re.fullmatch(
        r"(?:is there (?:a |an )?|are there (?:any )?)([a-z]+)(?: in (?:the|this) (?:image|picture|photo|scene))?",
        q,
    )
    if m and (obj := noun(m[1])):
        return ("presence", (f"图里有{obj}吗？", f"能看到{obj}吗？"), yes_no.get(a))
    if q in ("is it raining", "is it sunny", "is it daytime", "is it snowing", "is it night"):
        x = {
            "is it raining": "下雨",
            "is it sunny": "晴天",
            "is it daytime": "白天",
            "is it snowing": "下雪",
            "is it night": "晚上",
        }[q]
        return ("weather", (f"现在是{x}吗？",) if x not in ("下雨", "下雪") else (f"正在{x}吗？",), yes_no.get(a))
    return None


def translated(records, training=False):
    for row in records:
        result = translate(row["question"], row["answer"])
        if not result or result[2] is None:
            continue
        category, prompts, a = result
        # Keep one deterministic rendering per source question for evaluation.
        for prompt in prompts if training else prompts[:1]:
            yield dict(id=row["id"], image=row["image"], category=category, question=prompt, answer=a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    for split in ["train", "dev", "test"]:
        d = torch.load(args.root / f"{split}.pt", map_location="cpu", weights_only=True)
        zh = list(translated(d["records"], training=split == "train"))
        print(split, len(zh), Counter(x["category"] for x in zh))
        if split != "test":
            torch.save({**d, "records": d["records"] + zh}, args.root / f"mixed-{split}.pt")
        if split != "train":
            torch.save({**d, "records": zh}, args.root / f"zh-{split}.pt")


if __name__ == "__main__":
    main()

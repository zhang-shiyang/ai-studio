"""
Curated Prompt Inspiration Library & User Custom Favorites for AI Studio.
Covers: 古风仙侠, 鬼刀写实CG, 剧场版二次元, 电影真人实拍, 视频运镜动作, 微短剧创意.
"""
from __future__ import annotations
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from .config import OUTPUT_DIR

FAVORITES_FILE = OUTPUT_DIR / "prompt_favorites.json"

CATEGORIES = [
    "古风仙侠",
    "鬼刀写实CG",
    "剧场版二次元",
    "电影真人实拍",
    "视频运镜动作",
    "微短剧创意",
]

BUILTIN_PROMPTS: List[Dict[str, Any]] = [
    # ===== 古风仙侠 =====
    {
        "id": "bi_xx_1",
        "title": "云海御剑仙女",
        "category": "古风仙侠",
        "target": "single",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "中国古典仙侠电影级全身远景，身穿月白交领长裙与淡青薄纱的女剑客脚踏宽阔古剑御剑飞行，长发与青色丝带向左后方飘展，下方群峰穿出翻涌云海，金色晨光勾勒衣缘与剑锋轮廓，镜头平稳跟拍",
    },
    {
        "id": "bi_xx_2",
        "title": "紫灵月夜碧玉亭",
        "category": "古风仙侠",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "绝美古风修仙紫衣仙子立于月夜碧玉仙亭，黑发如瀑垂落腰际，紫晶银冠与精致流苏耳坠，紫眸含霜微带冷艳，半透明淡紫罗纱在夜风中轻扬，身后满月悬于云海仙山之间，冷银月光与暖灯笼光交织",
    },
    {
        "id": "bi_xx_3",
        "title": "雨夜江南油纸伞",
        "category": "古风仙侠",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "电影级古风实拍中景，细雨朦胧的江南青石长巷，青衣白纱女侠撑着油纸伞缓步前行，雨水顺着伞沿滴落成珠，两侧青色灯笼在雨雾中泛着微光，镜头缓慢向前跟拍，氛围清冷幽静",
    },
    {
        "id": "bi_xx_4",
        "title": "竹林晨雾拔剑特写",
        "category": "古风仙侠",
        "target": "single",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "电影级古风动作近景，清晨迷雾缭绕的翠绿竹林中，青衣女剑客眼神瞬间凌厉，右手利落拔出古剑横于胸前，寒光映照精致脸庞，几片青竹叶随剑气缓慢飞掠镜头前，浅景深电影质感",
    },
    {
        "id": "bi_xx_5",
        "title": "红梅雪夜抚琴",
        "category": "古风仙侠",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "大雪纷飞的古风庭院，身着绯红绣金大氅的白衣女子坐于红梅树下抚琴，雪花轻轻落在她乌黑的发髻与琴弦上，暖黄灯火照亮脸庞与飞舞的红梅花瓣，极致唯美国风电影构图",
    },

    # ===== 鬼刀写实CG =====
    {
        "id": "bi_gb_1",
        "title": "冰公主哥特圣殿",
        "category": "鬼刀写实CG",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "银白长发的绝美冰公主站在高耸哥特圣殿露台，头戴蓝宝石镂空银冠，身着半透明冰蓝蕾丝与真丝长礼服，圣洁丁达尔光束穿过乌云洒在玉质肌肤上，纯白羽毛与冰晶在空气中缓缓飘落",
    },
    {
        "id": "bi_gb_2",
        "title": "海琴烟火光女骑士",
        "category": "鬼刀写实CG",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "酒红波浪长发、金色瞳孔的傲气贵族少女骑士，身着深蓝金线刺绣华丽礼服与轻甲，站在雨夜城堡石桥栏杆旁，身后橙红火光与冰冷雨雾形成强烈冷暖对比，史诗级体积光厚涂油画质感",
    },
    {
        "id": "bi_gb_3",
        "title": "风铃公主黑纱回眸",
        "category": "鬼刀写实CG",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "神秘绝美的黑发蓝瞳异域公主，头戴暗金月牙冠与半透明黑纱，在金色黄昏的沙漠古城遗迹中轻轻回眸，细腻珠翠饰品反射暖金夕阳光芒，风沙与金粉在逆光中轻舞",
    },
    {
        "id": "bi_gb_4",
        "title": "深海人鱼秘境",
        "category": "鬼刀写实CG",
        "target": "single",
        "preset_hint": "ghostblade_cg",
        "prompt": "深海琉璃神殿中的绝美银发人鱼少女，半透明珠光鱼尾泛着蓝紫极光，成群发光水母与细密气泡环绕四周，上方海面穿透下梦幻湛蓝水下丁达尔光柱，极精细CG原画",
    },

    # ===== 剧场版二次元 =====
    {
        "id": "bi_an_1",
        "title": "龙族诺诺红发天台",
        "category": "剧场版二次元",
        "target": "single",
        "preset_hint": "anime_25d",
        "prompt": "剧场版精细动画插画，暗红色飘逸长发、英气明艳的红发少女站在黄昏学院天台栏杆边，身穿深蓝暗金学院制服，晚风吹乱红发与领结，身后是漫天晚霞与宏伟欧式钟楼，新海诚级光影",
    },
    {
        "id": "bi_an_2",
        "title": "樱花雨海边电车站",
        "category": "剧场版二次元",
        "target": "single",
        "preset_hint": "anime_movie_video",
        "prompt": "剧场版动画电影镜头，湛蓝海边铁道小站，黑长直水手服少女站在护栏前迎着海风轻笑，漫天粉白樱花花瓣随风飘过，远方橘红色夕阳与波光粼粼的海面，镜头缓缓平移",
    },
    {
        "id": "bi_an_3",
        "title": "赛博雨夜霓虹少女",
        "category": "剧场版二次元",
        "target": "single",
        "preset_hint": "anime_25d",
        "prompt": "高精细赛博朋克二次元精绘，银色短发佩戴全息目镜的机能风少女站在雨夜霓虹天桥，身披发光透明雨衣，背后是青红交错的未来都市全息广告牌与湿润倒影，电影级色散光效",
    },
    {
        "id": "bi_an_4",
        "title": "神社夏夜萤火虫",
        "category": "剧场版二次元",
        "target": "single",
        "preset_hint": "anime_movie_video",
        "prompt": "唯美日系剧场版动画，夏夜森林里的朱红色鸟居长阶，身穿浅蓝浴衣手提纸灯笼的少女缓步上行，无数金色萤火虫在深蓝夜空中飞舞闪烁，微风吹动发丝与衣角",
    },

    # ===== 电影真人实拍 =====
    {
        "id": "bi_rl_1",
        "title": "东京雨后夕阳回眸",
        "category": "电影真人实拍",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "35mm 电影实拍镜头，雨后金色夕阳下的东京街头咖啡馆窗边，身穿米色风衣的年轻亚洲女孩温柔回眸微笑，湿润路面反射柔和车灯与晚霞，浅景深虚化，王家卫电影色彩质感",
    },
    {
        "id": "bi_rl_2",
        "title": "雪地红衣逆光特写",
        "category": "电影真人实拍",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "电影级人像特写，漫天飞雪的冬日白桦林，身穿正红色羊毛斗篷的年轻女子微微仰头接住飘落的雪花，白雪映衬通透肌肤与灵动双眼，自然逆光发丝发光，慢动作微风拂面",
    },
    {
        "id": "bi_rl_3",
        "title": "海边公路日落敞篷",
        "category": "电影真人实拍",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "电影质感跟拍镜头，金色落日余晖洒满加州海滨公路，白色针织裙女孩站在海岸护栏边迎着海风张开双臂，长发被暖橘色夕阳染成金边，海浪拍打礁石，温暖治愈胶片色调",
    },
    {
        "id": "bi_rl_4",
        "title": "咖啡馆热气与书页",
        "category": "电影真人实拍",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "温馨电影特写，午后阳光斜射进复古木质咖啡馆，桌上手冲咖啡杯升起袅袅白气，年轻女孩安静翻动书页嘴角带着浅笑，空气中尘埃在光束里轻轻漂浮，慢速推镜",
    },

    # ===== 视频运镜动作 =====
    {
        "id": "bi_mv_1",
        "title": "高燃剑气斩破迷雾",
        "category": "视频运镜动作",
        "target": "single",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "高动态电影动作镜头，人物凌空旋身利落拔剑横扫，一道耀眼青白色剑气光刃瞬间划破屏幕，将漫天飞叶与浓雾一分为二，衣袂与长发在气浪中剧烈翻飞，镜头急速环绕跟拍",
    },
    {
        "id": "bi_mv_2",
        "title": "希区柯克式缓慢推镜",
        "category": "视频运镜动作",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "电影级缓慢推镜特写，人物站在霓虹闪烁的雨夜十字路口中央保持不动，周围撑伞的人群快速流动虚化，镜头稳步推进至人物冷静深邃的双眼，雨水顺着脸颊滑落",
    },
    {
        "id": "bi_mv_3",
        "title": "穿越云海史诗拉远",
        "category": "视频运镜动作",
        "target": "single",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "航拍史诗级拉远镜头，从悬崖边人物的背影特写开始，镜头一路向后高空拉升，展现出脚下万丈云海、悬浮仙山群峰与破云而出的万丈金色朝阳，气势恢宏",
    },
    {
        "id": "bi_mv_4",
        "title": "子弹时间慢动作回眸",
        "category": "视频运镜动作",
        "target": "single",
        "preset_hint": "real_cinema_video",
        "prompt": "120帧超慢动作镜头，樱花与雨丝仿佛在空中凝固悬浮，主角缓缓转过头来眼神直视镜头，发丝与丝绸披帛在慢动作中优雅飘散，镜头以半圆弧度环绕人物移动",
    },

    # ===== 微短剧完整创意（直接填入「一句话自动拆镜」）=====
    {
        "id": "bi_dr_1",
        "title": "《雨夜客栈破局》古风悬疑",
        "category": "微短剧创意",
        "target": "drama",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "暴雨夜，青衣女剑客独自走进荒郊古镇客栈查探师门秘籍下落，推门发现桌上半块带血碎玉，忽然窗外杀机逼近，她拔剑一击斩破雨幕击退伏兵，最终御剑消失在雷电云海之中。",
    },
    {
        "id": "bi_dr_2",
        "title": "《云海寻剑》仙侠史诗",
        "category": "微短剧创意",
        "target": "drama",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "三年前师门蒙冤，青衣女剑客踏上云崖古亭寻找线索，在亭中唤醒尘封古剑，面对竹林袭来的神秘劲风一剑破雾，破晓时分踏剑凌空奔赴远方讨回公道。",
    },
    {
        "id": "bi_dr_3",
        "title": "《赛博雨夜信使》科幻动作",
        "category": "微短剧创意",
        "target": "drama",
        "preset_hint": "real_cinema_video",
        "prompt": "2099年暴雨霓虹都市，身怀绝密芯片的女信使在摩天楼天台躲避无人机追捕，她纵身跃过广告牌霓虹光幕，启动手腕全息护盾震开追兵，最终在黎明前将芯片成功送达。",
    },
    {
        "id": "bi_dr_4",
        "title": "《末班电车的约定》日系治愈",
        "category": "微短剧创意",
        "target": "drama",
        "preset_hint": "anime_movie_video",
        "prompt": "盛夏黄昏的海边小站，少女手握一张泛黄旧车票等待多年未见的故人，樱花随海风飘落，当橘红色夕阳下的末班电车缓缓停靠，车门打开那一刻她露出了释怀而灿烂的微笑。",
    },
    {
        "id": "bi_dr_5",
        "title": "《雪夜孤城》武侠复仇",
        "category": "微短剧创意",
        "target": "drama",
        "preset_hint": "tela_h3_audio_video",
        "prompt": "大雪封山的边关孤城，红衣女侠独自策马穿过风雪城门，在火光摇曳的演武场拔刀面对强敌，刀光卷起漫天飞雪一招定胜负，天明雪停后她收刀转身，只留下一行没入远方的脚印。",
    },
]


def load_favorites() -> List[Dict[str, Any]]:
    if not FAVORITES_FILE.exists():
        return []
    try:
        data = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_favorites(items: List[Dict[str, Any]]) -> None:
    FAVORITES_FILE.parent.mkdir(parents=True, exist_ok=True)
    FAVORITES_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def add_favorite(title: str, prompt: str, category: str = "古风仙侠", target: str = "single") -> Dict[str, Any]:
    items = load_favorites()
    entry = {
        "id": "fav_" + uuid.uuid4().hex[:8],
        "title": (title or "我的收藏提示词").strip()[:40],
        "category": category if category in CATEGORIES else "古风仙侠",
        "target": "drama" if target == "drama" else "single",
        "preset_hint": "",
        "prompt": prompt.strip(),
        "is_favorite": True,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    items.insert(0, entry)
    save_favorites(items)
    return entry


def delete_favorite(fav_id: str) -> bool:
    items = load_favorites()
    new_items = [x for x in items if x.get("id") != fav_id]
    if len(new_items) == len(items):
        return False
    save_favorites(new_items)
    return True


def get_library_payload() -> Dict[str, Any]:
    return {
        "categories": CATEGORIES,
        "items": BUILTIN_PROMPTS,
        "favorites": load_favorites(),
    }

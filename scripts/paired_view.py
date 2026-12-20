"""Local HTML snapshot, regenerated after each paired world."""
from datetime import datetime

TITLES = {"wood": "采木", "shelter": "庇护", "survive_day": "整局"}
NAMES = dict(log3="获得 3 根原木", log3_alive="获得 3 根原木且局末存活", log5="获得 5 根原木", log1_1200="1200 刻内拿到第一根原木",
             sealed="有效封顶", safe_stay="封顶并停留 400 刻，结束时存活", survived="局末存活",
             survived_day="存活一天", timely="及时封顶", tool="放置工作台并获得木镐",
             tool_and_timely="工具与及时封顶均完成")


def render(report):
    def row(label, *items):
        return "<tr><td>"+label+"</td>"+"".join(f"<td>{v}</td>" for v in items)+"</tr>"
    def fraction(a, n):
        return f"{a}/{n} · {100*a/n:.1f}%" if n else "—"
    def table(headers, body):
        return "<table><thead>"+row(*headers)+"</thead><tbody>"+body+"</tbody></table>"
    content = []
    for task, title in TITLES.items():
        if task not in report:
            continue
        item = report[task]
        metrics = ""
        for key, m in item["metrics"].items():
            delta = m["delta_pp"]
            color = "green" if delta>0 else "red" if delta<0 else ""
            metrics += row(NAMES[key],fraction(m["A1"],m["n"]),fraction(m["A2"],m["n"]),
                           f'<b class="{color}">{delta:+.1f}</b>',f'{m["wins"]} / {m["losses"]}')
        tab = table(["成功条件","第一版","第二版","变化（百分点）","新增成功 / 退步"],metrics)
        q = item["quality"]
        if task=="survive_day":
            labels=""
            for k,t in [("A1","第一版"),("A2_raw","第二版原始"),("A2_filtered","第二版清洗后")]:
                s=q[k]
                share = f'{100*s["top_map_share"]:.1f}%' if s["top_map_share"] else "—"
                labels += row(t,s["escapes"],s["selected"],share," / ".join(str(s["labels"].get(g,0))
                                                  for g in ("wood","table","pickaxe","shelter")))
            quality = table(["规划标签","脱险事件","多选样本","最大单图占比","木 / 台 / 镐 / 庇护"],labels)
        else:
            labels=""
            for k,t in [("A1","第一版"),("A2","第二版")]:
                s=q[k]
                labels += row(t,s["raw"],fraction(s["raw_failed"],s["raw"]),s["kept"],
                              fraction(s["kept_failed"],s["kept"]), s["kept_val"])
            quality = table(["动作样本","原始行数","来自失败局","筛选保留","保留中来自失败局","其中验证行"],labels)
            if task=="shelter":
                quality += "<p>原始封顶尝试次数　"+"　→　".join(
                    f'{s["seal_attempts"]} 次（失败局 {s["failed_episode_seals"]} 次）' for s in q.values())+"</p>"
        maps = " · ".join(str(n) for n in item["seeds"])
        content.append(f'<section><h2>{title} · {len(item["seeds"])} 张配对地图</h2>{tab}{quality}<small>地图　{maps}</small></section>')
    total = report["planned"]
    n = report["completed"]
    progress = "复采完成" if n==total else "部分结果 · 优先复采第一版失败地图"
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第二版专家 · 同地图对比</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f7;color:#15273a;margin:30px auto;padding:0 16px;max-width:1020px;font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif}
section,header{background:white;border-radius:12px;margin:18px 0;padding:20px 26px;overflow:auto}header{background:#132e42;color:white}
h1,h2,p{margin:6px 0}h1{font-size:25px}h2{font-size:19px}small{color:#536379}
table{border-collapse:collapse;width:100%;margin:16px 0;font-variant-numeric:tabular-nums;white-space:nowrap}
td{border-bottom:1px solid #e5e9ed;text-align:right;padding:7px}td:first-child{text-align:left}
thead{background:#edf3f7;font-weight:bold;font-size:13px}.green{color:#087054}.red{color:#bd412c}
progress{width:100%;accent-color:#3dbaae}a{color:#165480}footer{font-size:13px}
</style>""" + f"""
<header><h1>真实 Minecraft · 第二版专家同地图对比</h1>
{progress}　{n}/{total} 局　·　{datetime.now():%Y-%m-%d %H:%M:%S}
<progress max="{total}" value="{n}"></progress></header>
<p>只比较两版均完成的同任务、同种子、同等待时长轨迹。第一版截断和额外补采仅计入进度。每张地图每版各一局。</p>
{''.join(content)}
<footer>成功率由原始局计算。动作筛选采用各版实际导出规则，失败局按课程任务判定，封顶后死亡另看安全停留。
规划去重保留第一次同资源、同阶段、同选择的样本。<br>
<a href="paired.csv">逐图对比 CSV</a> · <a href="comparison.json">统计 JSON</a></footer></html>"""

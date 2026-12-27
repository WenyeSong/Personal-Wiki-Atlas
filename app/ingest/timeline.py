"""从 Wiki 页面的事实中整理出按时间排列的事件，供页面展示时间线。

保留原文的时间精度和已发布的页面数据。
"""
import re

from app.models import Fact, TimelineEvent

_DATE = re.compile(
    r"(?<![0-9])((?:19|20)\d{2})(?:年(?:第?([一二三四1-4])季度|(\d{1,2})月(?:(\d{1,2})日)?)?"
    r"|-(\d{1,2})(?:-(\d{1,2}))?|-Q([1-4]))(?!\d)"
)
_ACTION = re.compile("成立|上市|收购|并购|完成融资|发布|生效|废止|离任|任命|获批|投产|签署|宣布|清盘|上调|下调")


def legacy_event(statement: str) -> TimelineEvent | None:
    dates = _DATE.findall(statement)
    # 报告期、比较区间和不确定表述不作为实际发生时间。
    if re.search(r"(?:年|月|季度|Q[1-4])(?:度|年报|季报|报|财报|业绩|末|初|起|前|后)", statement):
        return None
    if len(dates) != 1 or not _ACTION.search(statement) or re.search(
        r"预计|预测|计划|拟|将|可能|有望|尚未|未能|未上市|未完成|已于近期|不再|争取|力争|预期|截至|以来|期间|上半年|下半年|年初|年底|年末|\d{4}[-至—]\d{4}", statement
    ):
        return None
    year, quarter, month, day, iso_month, iso_day, iso_quarter = dates[0]
    value = year
    if quarter or iso_quarter:
        value += "-Q" + (quarter or iso_quarter).translate(str.maketrans("一二三四", "1234"))
    elif month or iso_month:
        value += "-" + (month or iso_month).zfill(2)
        if day or iso_day:
            value += "-" + (day or iso_day).zfill(2)
    try:
        return TimelineEvent(date=value, title=statement, kind="历史事件", status="occurred")
    except ValueError:
        return None


# 从事实列表中筛选并合并事件，返回按时间倒序排列的事实列表。
def build_timeline(facts: list[Fact]) -> list[Fact]:
    rows = {}
    for fact in facts:
        event = fact.event or legacy_event(fact.statement)
        if not event:
            continue
        key = (event.date, event.status, fact.statement)
        previous = rows.get(key)
        refs = list(dict.fromkeys([*(previous.sources if previous else []), *fact.sources]))
        rows[key] = fact.model_copy(update={"event": fact.event or (previous.event if previous else event),
                                           "sources": refs})
    return sorted(rows.values(), key=lambda row: row.event.sort_key, reverse=True)

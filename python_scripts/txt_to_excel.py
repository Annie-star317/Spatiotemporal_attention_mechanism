import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openpyxl import Workbook, load_workbook


DEFAULT_JSON = Path(
    r"D:\compare_project_Spatiotemporal_attention_mechanism\project_Spatiotemporal_attention_mechanism\python_scripts\PPO\log\catch_log\catch_log_TCN.json"
)
# 模板
DEFAULT_TEMPLATE_XLSX = Path(
    r"D:\compare_project_Spatiotemporal_attention_mechanism\project_Spatiotemporal_attention_mechanism\python_scripts\PPO\log\catch_log\训练成功率分析-全部数据CBAM.xlsx"
)

TOP_N_KEYS = [30, 40, 50, 60, 70, 100]
INTERVAL_KEYS: List[Tuple[int, int]] = [
    (0, 50),
    (50, 100),
    (100, 200),
    (200, 300),
    (300, 400),
]
TEST_GOAL_PATTERN = re.compile(r"^test_goal(?:_(\d+))?$")


def format_probability(count_1: int, total_count: int) -> float:
    if total_count <= 0:
        return 0.0
    return count_1 / total_count


def analyze_test_goal_record(test_goal: List[int], name: str, source_file: Path) -> Dict[str, object]:
    episode_match = re.search(r"(\d+)$", name)
    record: Dict[str, object] = {
        "source_file": source_file.name,
        "array_name": name,
        "episode": int(episode_match.group(1)) if episode_match else None,
        "array_length": len(test_goal),
    }

    for n in TOP_N_KEYS:
        record[f"top_{n}_count"] = None
        record[f"top_{n}_prob"] = None
        if n <= len(test_goal):
            sub_array = test_goal[:n]
            count_1 = sub_array.count(1)
            record[f"top_{n}_count"] = count_1
            record[f"top_{n}_prob"] = format_probability(count_1, n)

    for start, end in INTERVAL_KEYS:
        record[f"interval_{start}_{end}_total"] = None
        record[f"interval_{start}_{end}_count"] = None
        record[f"interval_{start}_{end}_prob"] = None

        if start >= len(test_goal):
            continue

        actual_end = min(end, len(test_goal))
        sub_array = test_goal[start:actual_end]
        interval_count = len(sub_array)
        if interval_count == 0:
            continue

        count_1 = sub_array.count(1)
        record[f"interval_{start}_{end}_total"] = interval_count
        record[f"interval_{start}_{end}_count"] = count_1
        record[f"interval_{start}_{end}_prob"] = format_probability(count_1, interval_count)

    return record


def extract_test_goal_items(json_path: Path) -> List[Tuple[int, str, List[int]]]:
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        return []

    matched_items: List[Tuple[int, str, List[int]]] = []
    for key, value in data.items():
        match = TEST_GOAL_PATTERN.match(key)
        if not match or not isinstance(value, list):
            continue
        if not all(item in (0, 1) for item in value):
            continue

        suffix = match.group(1)
        sort_key = int(suffix) if suffix is not None else -1
        matched_items.append((sort_key, key, value))

    matched_items.sort(key=lambda item: item[0])
    return matched_items


def resolve_json_files(input_path: Path) -> List[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入路径: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() != ".json":
            raise ValueError(f"输入文件不是 JSON: {input_path}")
        return [input_path]

    if input_path.is_dir():
        json_files = sorted(input_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"目录中没有 JSON 文件: {input_path}")
        return json_files

    raise ValueError(f"输入路径既不是文件也不是目录: {input_path}")


def parse_json_records(input_path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for json_file in resolve_json_files(input_path):
        for _, key, test_goal in extract_test_goal_items(json_file):
            records.append(analyze_test_goal_record(test_goal, key, json_file))

    records.sort(key=lambda rec: ((rec.get("episode") is None), rec.get("episode") or 0, str(rec.get("array_name"))))
    return records


def get_headers() -> List[str]:
    headers = ["source_file", "array_name", "episode", "array_length"]
    for n in TOP_N_KEYS:
        headers.extend([f"top_{n}_count", f"top_{n}_prob"])
    for start, end in INTERVAL_KEYS:
        headers.extend(
            [
                f"interval_{start}_{end}_total",
                f"interval_{start}_{end}_count",
                f"interval_{start}_{end}_prob",
            ]
        )
    return headers


def write_to_new_sheet(records: List[Dict[str, object]], xlsx_path: Path, sheet_name: str) -> None:
    if xlsx_path.exists():
        wb = load_workbook(xlsx_path)
    else:
        wb = Workbook()
        default_sheet = wb.active
        if default_sheet is not None and default_sheet.title == "Sheet":
            wb.remove(default_sheet)

    if sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        ws.delete_rows(1, ws.max_row)
    else:
        ws = wb.create_sheet(title=sheet_name)

    headers = get_headers()
    for col, header in enumerate(headers, start=1):
        ws.cell(row=1, column=col, value=header)

    for row_idx, rec in enumerate(records, start=2):
        for col_idx, header in enumerate(headers, start=1):
            ws.cell(row=row_idx, column=col_idx, value=rec.get(header))

    wb.save(xlsx_path)


def _norm_header(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _to_int_or_none(value: object) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _get_template_sheet_and_columns(wb, sheet_name: Optional[str] = None):
    required_top = {str(n) for n in TOP_N_KEYS}
    required_intervals = {f"{s}-{e}" for s, e in INTERVAL_KEYS}
    candidate_sheets = [sheet_name] if sheet_name else wb.sheetnames

    for name in candidate_sheets:
        if name not in wb.sheetnames:
            continue

        ws = wb[name]
        col_map: Dict[str, int] = {}
        for c in range(1, ws.max_column + 1):
            key = _norm_header(ws.cell(2, c).value)
            if key:
                col_map[key] = c

        if required_top.issubset(col_map.keys()) and required_intervals.issubset(col_map.keys()):
            return ws, col_map

    need = ", ".join(sorted(required_top | required_intervals))
    raise ValueError(f"未找到匹配模板表头的工作表，请确认第 2 行包含这些列头: {need}")


def fill_vertical_sheet(ws, records: List[Dict[str, object]]) -> int:
    col_map: Dict[str, int] = {}
    for c in range(1, ws.max_column + 1):
        key = _norm_header(ws.cell(2, c).value)
        if key:
            col_map[key] = c

    required_top = {str(n) for n in TOP_N_KEYS}
    required_intervals = {f"{s}-{e}" for s, e in INTERVAL_KEYS}
    if not (required_top.issubset(col_map.keys()) and required_intervals.issubset(col_map.keys())):
        return 0

    data_start_row = 3
    episode_row: Dict[int, int] = {}
    for r in range(data_start_row, ws.max_row + 1):
        ep = _to_int_or_none(ws.cell(r, 1).value)
        if ep is not None:
            episode_row[ep] = r

    next_row = max(ws.max_row + 1, data_start_row)
    updated_cells = 0

    for rec in records:
        episode = rec.get("episode")
        if episode is None:
            continue
        episode = int(episode)

        row = episode_row.get(episode)
        if row is None:
            row = next_row
            next_row += 1
            episode_row[episode] = row

        ws.cell(row=row, column=1, value=episode)
        updated_cells += 1

        if ws.cell(row=row, column=2).value in (None, ""):
            ws.cell(row=row, column=2, value=f"=AVERAGE(H{row},K{row}:M{row})")
            updated_cells += 1

        for n in TOP_N_KEYS:
            col = col_map[str(n)]
            ws.cell(row=row, column=col, value=rec.get(f"top_{n}_prob"))
            updated_cells += 1

        for s, e in INTERVAL_KEYS:
            col = col_map[f"{s}-{e}"]
            ws.cell(row=row, column=col, value=rec.get(f"interval_{s}_{e}_prob"))
            updated_cells += 1

    return updated_cells


def _collect_records_by_episode(records: List[Dict[str, object]]) -> Dict[int, Dict[str, object]]:
    mapping: Dict[int, Dict[str, object]] = {}
    for rec in records:
        ep = rec.get("episode")
        if ep is not None:
            mapping[int(ep)] = rec
    return mapping


def _is_block_header_row(ws, row: int) -> bool:
    if row < 1 or row > ws.max_row:
        return False
    if ws.cell(row, 1).value in (None, ""):
        return False
    if ws.cell(row, 2).value not in (None, ""):
        return False

    numeric_count = 0
    for c in range(3, ws.max_column + 1):
        if _to_int_or_none(ws.cell(row, c).value) is not None:
            numeric_count += 1
    return numeric_count > 0


def _fill_one_block(ws, header_row: int, records_by_episode: Dict[int, Dict[str, object]]) -> int:
    episode_col: Dict[int, int] = {}
    for c in range(3, ws.max_column + 1):
        ep = _to_int_or_none(ws.cell(header_row, c).value)
        if ep is not None:
            episode_col[ep] = c

    row_map: Dict[str, int] = {}
    end_row = min(ws.max_row, header_row + 20)
    for r in range(header_row + 1, end_row + 1):
        if r != header_row + 1 and _is_block_header_row(ws, r):
            break

        key = _norm_header(ws.cell(r, 2).value)
        if key in {str(n) for n in TOP_N_KEYS}:
            row_map[key] = r
        elif key in {f"{s}-{e}" for s, e in INTERVAL_KEYS}:
            row_map[key] = r

    updated_cells = 0
    for episode, col in episode_col.items():
        rec = records_by_episode.get(episode)
        if rec is None:
            continue

        for n in TOP_N_KEYS:
            row = row_map.get(str(n))
            if row is None:
                continue
            ws.cell(row=row, column=col, value=rec.get(f"top_{n}_prob"))
            updated_cells += 1

        for s, e in INTERVAL_KEYS:
            row = row_map.get(f"{s}-{e}")
            if row is None:
                continue
            ws.cell(row=row, column=col, value=rec.get(f"interval_{s}_{e}_prob"))
            updated_cells += 1

    return updated_cells


def write_all_template_sheets(
    records: List[Dict[str, object]], xlsx_path: Path, sheet_name: Optional[str]
) -> List[str]:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"xlsx 文件不存在，template 模式需要已有模板文件: {xlsx_path}")

    wb = load_workbook(xlsx_path)
    records_by_episode = _collect_records_by_episode(records)
    touched_sheets: List[str] = []
    candidate_sheets = [sheet_name] if sheet_name else wb.sheetnames

    for name in candidate_sheets:
        if name not in wb.sheetnames:
            continue

        ws = wb[name]
        updated = 0
        updated += fill_vertical_sheet(ws, records)

        for r in range(1, ws.max_row + 1):
            if _is_block_header_row(ws, r):
                updated += _fill_one_block(ws, r, records_by_episode)

        if updated > 0:
            touched_sheets.append(name)

    wb.save(xlsx_path)
    return touched_sheets


def ensure_output_workbook(output_path: Path, template_path: Path) -> None:
    if output_path.exists():
        return
    if not template_path.exists():
        raise FileNotFoundError(f"模板文件不存在: {template_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(template_path, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="从 JSON 中提取 test_goal 统计并按模板写入 Excel。")
    parser.add_argument(
        "--json",
        "--input",
        dest="json_path",
        type=Path,
        default=DEFAULT_JSON,
        help=f"输入 JSON 文件或目录，默认: {DEFAULT_JSON}",
    )
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=None,
        help="输出 xlsx 路径；不填时默认在 JSON 同目录生成“同名_统计结果.xlsx”",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE_XLSX,
        help=f"Excel 模板路径，默认: {DEFAULT_TEMPLATE_XLSX}",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="template 模式下可指定目标工作表；不填则自动识别",
    )
    parser.add_argument(
        "--mode",
        choices=["template", "new-sheet"],
        default="template",
        help="template=按模板格式写入；new-sheet=输出普通明细表",
    )
    parser.add_argument(
        "--new-sheet-name",
        type=str,
        default="json导入结果",
        help="mode=new-sheet 时的工作表名",
    )
    args = parser.parse_args()

    input_path = args.json_path.expanduser().resolve()
    template_path = args.template.expanduser().resolve()
    if args.xlsx:
        xlsx_path = args.xlsx.expanduser().resolve()
    else:
        if input_path.is_dir():
            xlsx_path = input_path / "统计结果.xlsx"
        else:
            xlsx_path = input_path.with_name(f"{input_path.stem}_统计结果.xlsx")

    records = parse_json_records(input_path)
    if not records:
        raise ValueError("未在 JSON 中解析到任何 test_goal / test_goal_xxx 的 0-1 数组数据。")

    if args.mode == "template":
        ensure_output_workbook(xlsx_path, template_path)
        touched = write_all_template_sheets(records, xlsx_path, args.sheet)
        if not touched:
            raise ValueError("未找到可写入的模板工作表，请检查模板结构或 --sheet 参数。")
        print(f"已按模板写入 {len(records)} 条记录: {xlsx_path} -> {', '.join(touched)}")
        return

    write_to_new_sheet(records, xlsx_path, args.new_sheet_name)
    print(f"已从 JSON 直接生成 Excel: {xlsx_path}，共写入 {len(records)} 条记录，工作表: {args.new_sheet_name}")


if __name__ == "__main__":
    main()

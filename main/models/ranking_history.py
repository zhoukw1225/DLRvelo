"""Append dynamic LR-pair and target-gene rankings to one Excel workbook."""

import math
import os
from pathlib import Path
from uuid import uuid4

from openpyxl.styles import Alignment, Font, PatternFill


_SHEET_NAMES = ("lrpair", "toptg")


def _top_entries(names, scores, order, top_n):
    names = list(names)
    scores = list(scores)
    if len(scores) != len(names):
        raise ValueError(
            f"Names and scores must have the same length, got "
            f"{len(names)} and {len(scores)}."
        )

    ranked = []
    for raw_index in order:
        index = int(raw_index)
        if index < 0 or index >= len(names):
            raise IndexError(
                f"Ranking index {index} is outside the available name range "
                f"0..{len(names) - 1}."
            )
        score = float(scores[index])
        ranked.extend([str(names[index]), score if math.isfinite(score) else None])
        if len(ranked) == 2 * top_n:
            break
    return ranked + [None] * (2 * top_n - len(ranked))


def _migrate_legacy_name_only_layout(sheet, top_n):
    """Interleave blank score columns while preserving earlier name-only rows."""
    for name_column in range(top_n, 0, -1):
        sheet.insert_cols(name_column + 1, amount=1)


def _prepare_sheet(workbook, sheet_name, headers):
    if sheet_name in workbook.sheetnames:
        sheet = workbook[sheet_name]
    else:
        sheet = workbook.create_sheet(sheet_name)

    existing_headers = [sheet.cell(row=1, column=i).value for i in range(1, len(headers) + 1)]
    top_n = len(headers) // 2
    legacy_headers = [f"Top{i}" for i in range(1, top_n + 1)]
    if all(value is None for value in existing_headers):
        for column, header in enumerate(headers, start=1):
            sheet.cell(row=1, column=column, value=header)
    elif (
            existing_headers[:top_n] == legacy_headers
            and all(value is None for value in existing_headers[top_n:])):
        _migrate_legacy_name_only_layout(sheet, top_n)
        for column, header in enumerate(headers, start=1):
            sheet.cell(row=1, column=column, value=header)
    elif existing_headers != headers:
        raise ValueError(
            f"Worksheet {sheet_name!r} has unexpected headers: {existing_headers}. "
            f"Expected {headers}; the existing workbook was left unchanged."
        )

    sheet.freeze_panes = "A2"
    for column in range(1, len(headers) + 1):
        cell = sheet.cell(row=1, column=column)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(fill_type="solid", fgColor="1F4E78")
        cell.alignment = Alignment(horizontal="center", vertical="center")
        if column % 2 == 0:
            sheet.column_dimensions[cell.column_letter].width = 14
        else:
            sheet.column_dimensions[cell.column_letter].width = 24
    return sheet


def append_top_rankings_excel(
        lr_names,
        tg_names,
        lr_scores,
        tg_scores,
        lr_order,
        tg_order,
        output_path,
        top_n=10):
    """Append one run to ``lrpair`` and ``toptg`` without replacing old rows."""
    if int(top_n) < 1:
        raise ValueError("top_n must be at least 1.")
    top_n = int(top_n)

    from openpyxl import Workbook, load_workbook

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        label
        for rank in range(1, top_n + 1)
        for label in (f"Top{rank}_name", f"Top{rank}_score")
    ]

    if output_path.exists():
        workbook = load_workbook(output_path)
    else:
        workbook = Workbook()
        workbook.active.title = _SHEET_NAMES[0]
        workbook.create_sheet(_SHEET_NAMES[1])

    temp_path = output_path.with_name(
        f".{output_path.stem}.{uuid4().hex}.tmp.xlsx"
    )
    try:
        lr_sheet = _prepare_sheet(workbook, _SHEET_NAMES[0], headers)
        tg_sheet = _prepare_sheet(workbook, _SHEET_NAMES[1], headers)

        lr_sheet.append(_top_entries(lr_names, lr_scores, lr_order, top_n))
        tg_sheet.append(_top_entries(tg_names, tg_scores, tg_order, top_n))
        lr_row = lr_sheet.max_row
        tg_row = tg_sheet.max_row
        for sheet, row in ((lr_sheet, lr_row), (tg_sheet, tg_row)):
            for score_column in range(2, 2 * top_n + 1, 2):
                sheet.cell(row=row, column=score_column).number_format = "0.000000E+00"

        workbook.save(temp_path)
        workbook.close()
        os.replace(temp_path, output_path)
    except PermissionError as exc:
        workbook.close()
        if temp_path.exists():
            temp_path.unlink()
        raise PermissionError(
            f"Cannot update {output_path}. Close the workbook in Excel and run "
            "this ranking step again."
        ) from exc
    except Exception:
        workbook.close()
        if temp_path.exists():
            temp_path.unlink()
        raise

    return {
        "path": str(output_path),
        "lrpair_row": int(lr_row),
        "toptg_row": int(tg_row),
    }

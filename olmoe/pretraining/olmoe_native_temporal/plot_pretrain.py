#!/usr/bin/env python3
"""从 OLMoE 预训练的 diagnostics.xlsx 绘制 SVG 和可离线打开的中文图册。
用法：python plot_pretrain.py diagnostics.xlsx [--out 目录] [--by-module]
仅依赖 openpyxl。每个种子单独成图，原始工作簿只读。
"""
from functools import partial

if __package__:
    from . import olmoe_workbook as workbook
else:
    import olmoe_workbook as workbook


profile = workbook.WorkbookProfile(pretraining=True, coordinate_labels=True)
# The temporal plotter and the batch gallery also import these Python APIs.
Chart = workbook.Chart
PROJECTIONS = workbook.PROJECTIONS
png_writer = workbook.png_writer
render = partial(workbook.render, profile=profile)
read_data = partial(workbook.read_data, profile=profile)
write_gallery = partial(workbook.write_gallery, profile=profile)
standard_row = partial(workbook.standard_row, profile=profile)
gallery_entry = partial(workbook.gallery_entry, profile=profile)
write_dashboard = partial(workbook.write_dashboard, profile=profile)
main = partial(workbook.main, profile=profile, description=__doc__)
BASE_SHEETS = workbook.BASE_SHEETS - {"偏差_累积"} | {profile.bias_sheet}
_STD_ERRORS = profile.error_metrics
HTML_HEAD = workbook.HTML_HEAD.replace(workbook.SFT.title, profile.title)


class SeedData(workbook.SeedData):
    def __init__(self, args):
        super().__init__(args, profile=profile)


class DetailPlots(workbook.DetailPlots):
    def __init__(self, args):
        super().__init__(args, profile=profile)


__all__ = [name for name in dir(workbook) if not name.startswith("_")
           and name not in {"SFT", "WorkbookProfile", "DEFAULT_XLSX"}]


def __getattr__(name):
    # Keep shared helpers available to existing imports from plot_pretrain.
    return getattr(workbook, name)


if __name__ == "__main__":
    main()

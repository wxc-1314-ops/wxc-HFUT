"""Memory-bounded, atomic spreadsheet export with sheet rollover."""
from pathlib import Path
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import PatternFill,Font
import numpy as np
import os


def workbook(path,groups,max_rows=500000):
    if not 1<=max_rows<=1048575:raise ValueError('工作表行数超限')
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    book=Workbook(write_only=True)
    def val(x):
        if isinstance(x,np.generic):x=x.item()
        if isinstance(x,float):return x if np.isfinite(x) else None
        if isinstance(x,str) and x.startswith(('=','+','-','@')):return "'"+x
        return x
    def begin(title,header,part):
        sheet=book.create_sheet(title if part==1 else title[:24]+f'_{part}')
        sheet.freeze_panes='B2'
        cells=[]
        for i,h in enumerate(header,1):
            width=58 if h in ('说明','详情','文件','训练人员','视频 SHA256','阈值说明') else max(17,2*len(h)+2)
            sheet.column_dimensions[get_column_letter(i)].width=width
            c=WriteOnlyCell(sheet,value=h)
            c.fill=PatternFill('solid',fgColor='123855')
            c.font=Font(color='FFFFFF',bold=True)
            cells.append(c)
        sheet.append(cells)
        return sheet
    tmp=path.with_suffix(f'.{os.getpid()}.tmp.xlsx')
    try:
        for title,header,rows in groups:
            part=1
            sheet=begin(title,header,part)
            n=0
            for row in rows:
                if n==max_rows:
                    sheet.auto_filter.ref=f'A1:{get_column_letter(len(header))}{n+1}'
                    sheet.close()
                    part+=1
                    sheet=begin(title,header,part)
                    n=0
                sheet.append([val(x) for x in row])
                n+=1
            sheet.auto_filter.ref=f'A1:{get_column_letter(len(header))}{n+1}'
            sheet.close()
        book.save(tmp)
        os.replace(tmp,path)
    finally:
        book.close()
        tmp.unlink(missing_ok=True)

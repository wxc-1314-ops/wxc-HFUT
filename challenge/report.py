from pathlib import Path
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import PatternFill,Font
import numpy as np
import os

def workbook(path,groups):
    path=Path(path)
    book=Workbook(write_only=True)
    def val(x):
        if isinstance(x,np.generic):x=x.item()
        if isinstance(x,float):return round(x,8) if np.isfinite(x) else None
        if isinstance(x,str) and x.startswith(('=','+','-','@')):return "'"+x
        return x
    for title,header,rows in groups:
        sheet=book.create_sheet(title)
        sheet.freeze_panes='B2'
        cells=[]
        for i,h in enumerate(header,1):
            sheet.column_dimensions[get_column_letter(i)].width=56 if h in ('说明','详情','文件','训练人员') else max(17,2*len(h)+2)
            c=WriteOnlyCell(sheet,value=h)
            c.fill=PatternFill('solid',fgColor='123855')
            c.font=Font(color='FFFFFF',bold=True)
            cells.append(c)
        sheet.append(cells)
        n=1
        for row in rows:
            sheet.append([val(x) for x in row])
            n+=1
        sheet.auto_filter.ref=f'A1:{get_column_letter(len(header))}{n}'
    tmp=path.with_suffix('.tmp.xlsx')
    book.save(tmp)
    os.replace(tmp,path)
